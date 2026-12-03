"""Fit the pictured standalone-sentence editor and freeze source-only development emissions."""

import argparse
import fcntl
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import joblib
from PIL import Image

from ilm.visual_lm.standalone_page import (
    DEFAULT_MODEL,
    ORDER,
    answer_image,
    pack,
    unpack,
)
from ilm.visual_lm.standalone_sentence import Page, VisualEditor, ink_key
from scripts.natural_reason_data import word

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/standalone_reviewed_sentence"
REGISTRATION = ROOT / "references/pictured_standalone_reviewed_fit_protocol.md"


def file_hash(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def sequence_hash(sequence):
    return sha256("\n".join(sequence).encode("ascii")).hexdigest()


def text_regions(row):
    lo, hi = row["span"]
    text = row["paragraph"]
    if text[lo:hi] != row["sentence"]:
        raise ValueError("Selected sentence and supplied source offsets differ")
    return dict(
        title=row["title"],
        section=" ".join(row["sections"]),
        before=text[:lo],
        sentence=text[lo:hi],
        after=text[hi:],
    )


class TrainingInk:
    """Render each distinct word once for addressing; predictions see only pixel keys."""

    def __init__(self):
        self.spellings = {}
        self.map_word = lru_cache(maxsize=None)(self._key)

    def _key(self, text):
        blob = word(text)
        if not blob:
            return None
        key = ink_key(blob)
        self.spellings.setdefault(key, text)
        return key

    def words(self, text):
        return tuple(key for s in text.split() if (key := self.map_word(s)) is not None)

    def page(self, row):
        return Page(
            **{field: self.words(text) for field, text in text_regions(row).items()}
        )

    def literal_pixels(self, keys):
        return {key: word(self.spellings[key]) for key in keys}


def source_page(row):
    regions = text_regions(row)
    return pack(
        {
            field: [blob for s in regions[field].split() if (blob := word(s))]
            for field in ORDER
        }
    )


def partition(row):
    value = sha256(("standalone-context-1|" + row["article_url"]).encode()).digest()
    return "ranking" if value[0] % 4 == 0 else "induction"


def png(image):
    out = BytesIO()
    image.save(out, format="PNG", compress_level=3)
    return out.getvalue()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def fit(source, destination, verified, *, full_title=False):
    editor = VisualEditor(full_title=full_title)
    ink = TrainingInk()
    counts, skipped, unusable = {}, {}, {}
    for side in ("induction", "ranking"):
        counts[side] = 0
        skipped[side] = []
        unusable[side] = []

        def records():
            observed = set()
            for row in source.samples("train"):
                sample_id = row["id"]
                targets = row["targets"]
                if (
                    sample_id in observed
                    or len(targets) != 1
                    or verified.get(sample_id)
                    != sha256(targets[0].encode()).hexdigest()
                ):
                    raise ValueError(
                        f"Unexpected target or duplicate verified id: {sample_id}"
                    )
                observed.add(sample_id)
                if partition(row) != side:
                    continue
                try:
                    page = ink.page(row)
                    answers = {ink.words(text) for text in row["targets"] if text}
                    answers.discard(())
                    if not page.sentence:
                        raise ValueError("empty selected sentence")
                except ValueError as exc:
                    skipped[side].append([row["id"], str(exc)])
                    continue
                if not answers:
                    unusable[side].append(row["id"])
                    continue
                counts[side] += 1
                yield page, answers
            if observed != verified.keys():
                raise ValueError("Missing individually accepted training examples")

        if side == "induction":
            for page, answers in records():
                editor.observe(page, answers)
            editor.freeze()
        else:
            receipt = editor.fit_ranker(records())
    package = editor, ink.literal_pixels(editor.literal_ids())
    joblib.dump(package, destination, compress=3)
    return dict(
        training_counts=counts,
        wider_title_items=editor.wider_title_items,
        render_errors=skipped,
        without_feasible_targets=unusable,
        rule_keys=len(editor.rules),
        rules=sum(len(rules) for _, rules in editor.rules.values()),
        learned_literal_surfaces=len(package[1]),
        **receipt,
    )


def generate(source, model, directory):
    editor, literals = joblib.load(model)
    rows = list(islice(source.inputs("dev"), 256))
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Repeated development ID")
    pages, rows_out = [], []
    with ZipFile(directory / "pixels.zip", "w") as z:
        for i, row in enumerate(rows):
            try:
                img = source_page(row)
                data = png(img)
                with Image.open(BytesIO(data)) as im:
                    page, palette = unpack(im)
            except ValueError as exc:
                pages.append(None)
                rows_out.append(
                    dict(id=row["id"], status="unrenderable", reason=str(exc))
                )
                continue
            pages.append((page, palette))
            name = f"{i:03d}/source.png"
            z.writestr(name, data)
            rows_out.append(
                dict(
                    id=row["id"],
                    status="ok",
                    source=name,
                    source_sha256=sha256(data).hexdigest(),
                )
            )
        for i, row in enumerate(rows_out):
            if pages[i] is None:
                continue
            page, palette = pages[i]
            j = None
            for step in range(1, len(rows)):
                choice = (i + step) % len(rows)
                if (
                    pages[choice] is not None
                    and rows[choice]["article_url"] != rows[i]["article_url"]
                ):
                    j = choice
                    break
            if j is None:
                raise ValueError("No second renderable article for exchanged context")
            other, other_ink = pages[j]
            changed = page.with_context(other)
            answer, candidates = editor.write(page)
            swapped, _ = editor.write(changed)
            row["donor_id"] = rows[j]["id"]
            row["reachable"] = sorted(sequence_hash(s) for s in candidates)
            row["arms"] = {}
            for arm, seq, ink in (
                ("trained", answer, palette),
                ("identity", page.sentence, palette),
                ("exchanged", swapped, palette | other_ink),
            ):
                name = f"{i:03d}/{arm}.png"
                data = png(answer_image(seq, ink, literals))
                z.writestr(name, data)
                row["arms"][arm] = dict(
                    image=name, sequence=seq, sha256=sha256(data).hexdigest()
                )
    return rows_out


def run(*, full_title=False):
    from scripts.etym import prepare_decontext as source
    from scripts.etym import prepare_verified_decontext as training

    if full_title:
        if not (WORK / "emissions.json").is_file():
            raise ValueError("First freeze emissions from the shortest-gap model")
        work = ROOT / "artifacts/standalone_full_title"
        model_path = ROOT / "models/standalone_full_title/editor.joblib"
        protocol = ROOT / "references/standalone_full_title_training_protocol.md"
    else:
        work, model_path, protocol = WORK, DEFAULT_MODEL, REGISTRATION

    bank = ROOT / "references/evidence/verified_decontext/bank.jsonl"
    verified = {}
    for line in bank.read_text().splitlines():
        entry = json.loads(line)
        if entry["accepted"]:
            if entry["id"] in verified:
                raise ValueError("Repeated approved training item")
            verified[entry["id"]] = entry["target_sha256"]
    if not verified:
        raise ValueError("No individually approved training examples")
    bindings = dict(
        source_builder_sha256=file_hash(Path(source.__file__)),
        training_builder_sha256=file_hash(Path(training.__file__)),
        reviewed_bank_sha256=file_hash(bank),
        data_preparation_sha256=file_hash(source.PUBLIC / "preparation.json"),
        protocol_sha256=file_hash(protocol),
    )

    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Launch on one assigned CPU core")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "owner.lock").open("a") as lock, TemporaryDirectory(dir=work) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (work / "emissions.json").exists():
            raise FileExistsError("Emissions already frozen")
        stage = Path(tmp)
        if model_path.exists() and not (work / "fit.json").exists():
            raise ValueError("Existing model has no matching training receipt")
        if not (work / "fit.json").exists():
            start = monotonic()
            receipt = fit(
                training, stage / "editor.joblib", verified, full_title=full_title
            )
            receipt.update(
                seconds=monotonic() - start,
                weights_sha256=file_hash(stage / "editor.joblib"),
                **bindings,
            )
            model_path.parent.mkdir(parents=True, exist_ok=True)
            (stage / "editor.joblib").replace(model_path)
            save(stage / "fit.json", receipt)
            (stage / "fit.json").replace(work / "fit.json")
        receipt = json.loads((work / "fit.json").read_bytes())
        if receipt["weights_sha256"] != file_hash(model_path) or any(
            receipt.get(key) != value for key, value in bindings.items()
        ):
            raise ValueError(
                "Training receipt and current model or corpus builder differ"
            )
        start = monotonic()
        rows = generate(source, model_path, stage)
        result = dict(
            cases=rows,
            **receipt,
            pixels_sha256=file_hash(stage / "pixels.zip"),
            generation_seconds=monotonic() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        if (
            result["peak_rss_kib"] >= 6 * (1024**2)
            or result["generation_seconds"] + receipt["seconds"] > 2700
        ):
            raise ValueError("Registered resource ceiling exceeded")
        save(stage / "emissions.json", result)
        for name in ("pixels.zip", "emissions.json"):
            (stage / name).replace(work / name)
        print(
            f"Sealed {len(rows)} development rows; {len([r for r in rows if r['status']=='ok'])} rendered"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-title",
        action="store_true",
        help="Also induce exact whole-title copy paths",
    )
    run(full_title=parser.parse_args().full_title)
