"""Verify frozen native commentary outputs and score linked clauses by headword."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/duan_commentary"
MODEL = ROOT / "models/duan_commentary/model.safetensors"
PUBLIC = ROOT / "references/evidence/duan_commentary"
PROTOCOL = ROOT / "references/duan_pictured_commentary_protocol.md"
STORED = ("learned", "lexical", "first")
ARMS = (*STORED, "exchanged")
SEED = 20261204
DRAWS = 10000
REGISTERED_PROTOCOL = "d5d2f3de4359b9ca64840f09092dd92a406234ff8dec76fafc05f76d5dd9a9e5"
PREPARATION_SHA = "10a432c8d8a15eda84add8adab0b73080275ee5c9bb58376ceaa76c39f09a1fa"
SOURCE_BANK = "6588a4c0d914e84cade347733cbe41e6ed737c76208ea03f5e594359b679e3f7"


def contiguous(needle, haystack):
    return any(
        haystack[k : k + len(needle)] == needle
        for k in range(len(haystack) - len(needle) + 1)
    )


def lexical_choice(note, clauses):
    def grams(seq):
        return Counter(seq), Counter(zip(seq, seq[1:]))

    def cosine(a, b):
        denom = (sum(x * x for x in a.values()) * sum(y * y for y in b.values())) ** 0.5
        return sum(n * b.get(k, 0) for k, n in a.items()) / denom if denom else 0.0

    q = grams(note)
    values = [[cosine(a, b) for a, b in zip(q, grams(c), strict=True)] for c in clauses]
    # The frozen control takes the mean of the two float32 cosine values.
    return int(np.asarray(values, dtype=np.float32).mean(axis=1).argmax())


def cyclic_donors(targets):
    n = len(targets)
    require(len(set(targets)) >= 2, "Entry has fewer than two answered clauses")
    return [
        next(j for step in range(1, n) if targets[j := (i + step) % n] != targets[i])
        for i in range(n)
    ]


def same_pixels(a, b, message):
    require(
        a.mode == b.mode == "L" and a.size == b.size and a.tobytes() == b.tobytes(),
        message,
    )


class Archive:
    """Authenticate each reference, including reused members shared by several arms."""

    def __init__(self, z):
        self.z = z
        self.used = {}
        names = z.namelist()
        require(len(names) == len(set(names)), "Repeated archive name")

    def blob(self, ref):
        require(set(ref) == {"member", "sha256"}, "Unexpected frozen image fields")
        name, digest = ref["member"], ref["sha256"]
        b = self.z.read(name)
        require(sha256(b).hexdigest() == digest, "PNG SHA mismatch: " + name)
        require(
            self.used.setdefault(name, digest) == digest, "Conflicting PNG bindings"
        )
        return b

    def image(self, ref):
        with Image.open(BytesIO(self.blob(ref))) as im:
            require(
                im.format == "PNG" and im.mode == "L", "Expected native grayscale PNG"
            )
            return im.copy()


def verify_sources(data, raster, model, read_answer, cases, archive):
    """Consume only source stores and pixels. The exchange is derived later."""
    pending = iter(cases)
    verified = []
    seen = set()
    palette = data.load_palette()
    for split in ("test", "demo"):
        for entry in data.inputs(split):
            clauses = tuple(tuple(c) for c in entry["clauses"])
            require(
                len(clauses) >= 2 and len(set(clauses)) == len(clauses),
                "Duplicate or missing clause",
            )
            page_ref = None
            first_index = len(verified)
            for note in entry["notes"]:
                row = next(pending, None)
                require(
                    row
                    and (row["id"], row["entry_id"], row["headword"], row["split"])
                    == (note["id"], entry["id"], entry["char"], split),
                    "Source ID, split, headword or order mismatch",
                )
                require(row["id"] not in seen, "Repeated note ID")
                seen.add(row["id"])
                require(
                    set(row)
                    == {
                        "id",
                        "entry_id",
                        "headword",
                        "split",
                        "page_png",
                        "note_png",
                        "arms",
                    },
                    "Unexpected frozen case fields",
                )
                if page_ref is None:
                    page_ref = row["page_png"]
                    page_img = archive.image(page_ref)
                    same_pixels(
                        page_img,
                        raster.pack_page(clauses, palette),
                        "Source page differs",
                    )
                    decoded, _ = raster.read_page(page_img)
                    require(
                        tuple(map(tuple, decoded)) == clauses,
                        "Candidate order differs in page",
                    )
                    replies = []
                    for i, c in enumerate(clauses):
                        answer = raster.reply_from_page(page_img, i)
                        same_pixels(
                            answer,
                            raster.pack_reply(c, palette),
                            "Candidate pixels differ from source crop",
                        )
                        replies.append(answer)
                else:
                    require(
                        row["page_png"]["sha256"] == page_ref["sha256"],
                        "Notes of one entry use different pages",
                    )
                    if row["page_png"]["member"] != page_ref["member"]:
                        same_pixels(
                            archive.image(row["page_png"]),
                            page_img,
                            "Duplicate page member differs",
                        )
                query = tuple(note["query"])
                image = archive.image(row["note_png"])
                same_pixels(
                    image, raster.pack_note(query, palette), "Source note differs"
                )
                decoded, _ = raster.read_note(image)
                require(tuple(decoded) == query, "Frozen note contains different ink")
                require(set(row["arms"]) == set(STORED), "Unexpected frozen arms")
                for arm in STORED:
                    emission = row["arms"][arm]
                    require(
                        set(emission) == {"index", "png"},
                        "Unexpected frozen decision fields",
                    )
                    index = emission["index"]
                    require(
                        isinstance(index, int)
                        and not isinstance(index, bool)
                        and 0 <= index < len(clauses),
                        "Invalid emitted clause",
                    )
                    output = archive.image(emission["png"])
                    same_pixels(
                        output, replies[index], "Frozen choice mismatches its answer"
                    )
                    actual_index, actual_image = read_answer(
                        model, page_img, image, arm=arm
                    )
                    require(
                        actual_index == index,
                        f"Normal PNG inference selected a different index for {arm}",
                    )
                    same_pixels(
                        actual_image,
                        output,
                        "Normal PNG inference returned different pixels",
                    )
                require(
                    row["arms"]["first"]["index"] == 0, "First-clause control index"
                )
                require(
                    row["arms"]["lexical"]["index"] == lexical_choice(query, clauses),
                    "Lexical control differs",
                )
                verified.append(
                    dict(
                        id=note["id"],
                        entry_id=entry["id"],
                        headword=entry["char"],
                        split=split,
                        page_png=row["page_png"],
                        note_png=row["note_png"],
                        arms=row["arms"],
                        clause_lengths=[len(c) for c in clauses],
                        clause_ink_sha256=[
                            sha256(
                                b"".join(bytes.fromhex(key) for key in c)
                            ).hexdigest()
                            for c in clauses
                        ],
                        note_length=len(query),
                        literal_indices=[
                            i for i, c in enumerate(clauses) if contiguous(c, query)
                        ],
                    )
                )
            require(len(verified) > first_index, "Empty admitted entry")
    require(next(pending, None) is None, "Unmatched emission beyond source population")
    require(
        set(archive.z.namelist()) == set(archive.used),
        "Unbound member in frozen archive",
    )
    return verified


def join_references(verified, data):
    it = iter(verified)
    rows = []
    for split in ("test", "demo"):
        for entry in data.references(split):
            block = []
            for note in entry["notes"]:
                v = next(it, None)
                require(
                    v
                    and (v["id"], v["entry_id"], v["headword"], v["split"])
                    == (note["id"], entry["id"], entry["char"], split),
                    "Reference identity or order mismatch",
                )
                target = note["target"]
                require(
                    isinstance(target, int)
                    and not isinstance(target, bool)
                    and 0 <= target < len(v["clause_lengths"]),
                    "Invalid linked clause",
                )
                literal = target in v["literal_indices"]
                require(
                    isinstance(note["literal"], bool) and literal == note["literal"],
                    "Literal flag disagrees with native ink",
                )
                block.append(
                    {k: w for k, w in v.items() if k != "literal_indices"}
                    | dict(
                        target=target,
                        literal=literal,
                        target_length=v["clause_lengths"][target],
                    )
                )
            donors = cyclic_donors([v["target"] for v in block])
            for v, j in zip(block, donors, strict=True):
                donor = block[j]
                require(
                    v["page_png"]["sha256"] == donor["page_png"]["sha256"],
                    "Exchanged donor page mismatch",
                )
                arms = v["arms"] | {"exchanged": donor["arms"]["learned"]}
                rows.append(
                    v
                    | dict(
                        exchanged_note_id=donor["id"],
                        exchanged_note_png=donor["note_png"],
                        arms=arms,
                        correct={k: arms[k]["index"] == v["target"] for k in ARMS},
                    )
                )
    require(next(it, None) is None, "Source rows with no reference")
    return rows


def paired(rows, arm):
    counts = Counter((r["correct"]["learned"], r["correct"][arm]) for r in rows)
    return dict(
        both=counts[True, True],
        gains=counts[True, False],
        losses=counts[False, True],
        neither=counts[False, False],
    )


def macro(rows, arm, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row["correct"][arm])
    if not groups:
        return None
    return sum(Fraction(sum(flags), len(flags)) for flags in groups.values()) / len(
        groups
    )


def interval(rows, draws=DRAWS):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["headword"]].append(
            int(r["correct"]["learned"]) - int(r["correct"]["lexical"])
        )
    means = np.array([sum(grouped[k]) / len(grouped[k]) for k in sorted(grouped)])
    if not len(means):
        return None
    rng = np.random.default_rng(SEED)
    diffs = np.empty(draws)
    for lo in range(0, draws, 64):
        block = diffs[lo : lo + 64]
        sample = rng.integers(len(means), size=(len(block), len(means)))
        block[:] = means[sample].mean(axis=1)
    return np.quantile(diffs, [0.025, 0.975], method="linear").tolist()


def group_summary(rows):
    if not rows:
        return dict(notes=0, entries=0, headwords=0)
    return dict(
        notes=len(rows),
        entries=len({r["entry_id"] for r in rows}),
        headwords=len({r["headword"] for r in rows}),
        arms={
            a: dict(
                correct=sum(r["correct"][a] for r in rows),
                note_accuracy=sum(r["correct"][a] for r in rows) / len(rows),
                entry_macro=float(macro(rows, a, "entry_id")),
                headword_macro=float(macro(rows, a, "headword")),
            )
            for a in ARMS
        },
        learned_paired={a: paired(rows, a) for a in ARMS if a != "learned"},
    )


def assessment(rows, draws=DRAWS):
    test = [r for r in rows if r["split"] == "test"]
    demo = [r for r in rows if r["split"] == "demo"]
    require(test, "Empty test split")
    nonliteral = [r for r in test if not r["literal"]]
    lower_upper = interval(test, draws)

    def diff(group, other):
        return macro(group, "learned", "headword") - macro(group, other, "headword")

    delta = diff(test, "lexical")
    nonlit = diff(nonliteral, "lexical") if nonliteral else None
    drop = diff(test, "exchanged")
    criteria = dict(
        paired_lower_above_zero=lower_upper[0] > 0,
        nonliteral_advantage_positive=nonlit is not None and nonlit > 0,
        exchanged_drop_at_least_ten_points=drop >= Fraction(1, 10),
    )
    lengths = defaultdict(list)
    for r in test:
        lengths[r["target_length"]].append(r)
    return dict(
        test=group_summary(test),
        test_literal=group_summary([r for r in test if r["literal"]]),
        test_nonliteral=group_summary(nonliteral),
        demo=group_summary(demo),
        test_by_target_glyph_length={
            k: dict(
                notes=len(v), correct={a: sum(r["correct"][a] for r in v) for a in ARMS}
            )
            for k, v in sorted(lengths.items())
        },
        headword_paired=dict(
            learned_minus_lexical=float(delta),
            bootstrap95=lower_upper,
            seed=SEED,
            draws=draws,
            nonliteral_learned_minus_lexical=float(nonlit)
            if nonlit is not None
            else None,
            learned_minus_exchanged=float(drop),
        ),
        criteria=criteria,
        qualified=all(criteria.values()),
    )


def selected(rows):
    result = {}
    test = [r for r in rows if r["split"] == "test"]
    for name, desired in [("first_gain", (True, False)), ("first_loss", (False, True))]:
        r = next(
            (
                r
                for r in test
                if (r["correct"]["learned"], r["correct"]["lexical"]) == desired
            ),
            None,
        )
        if r is not None:
            result[name] = r
    for i, r in enumerate(r for r in rows if r["split"] == "demo"):
        result[f"demo_{i:03d}"] = r
    return result


def authenticate(expected):
    require(
        bool(re.fullmatch(r"[a-f0-9]{64}", expected)),
        "An owner-supplied SHA-256 is required",
    )
    path = WORK / "freeze.json"
    require(sha(path) == expected, "Wrong owner-supplied freeze digest")
    seal = read(path)
    for key, file in {
        "protocol": PROTOCOL,
        "emissions": WORK / "emissions.json",
        "pixels": WORK / "pixels.zip",
        "model": MODEL,
        "fit": WORK / "fit/fit.json",
        "preparation": PUBLIC / "preparation.json",
        "cli": ROOT / "scripts/write_duan_commentary.py",
        "model_code": ROOT / "ilm/visual_lm/duan_reader.py",
        "page_code": ROOT / "ilm/visual_lm/duan_page.py",
        "prepared_source_code": ROOT / "scripts/etym/prepare_duan_commentary.py",
        "runner": ROOT / "scripts/train_duan_commentary.py",
    }.items():
        require(sha(file) == seal[key + "_sha256"], "Changed frozen binding: " + key)
    require(
        seal["preparation_sha256"] == PREPARATION_SHA,
        "Independent data-owner seal differs",
    )
    prep = read(PUBLIC / "preparation.json")
    require(
        seal["protocol_sha256"] == REGISTERED_PROTOCOL == prep["protocol_sha256"],
        "Unregistered protocol",
    )
    require(prep["source_sha256"] == SOURCE_BANK, "Unregistered source bank")
    return seal


def png_bytes(im):
    out = BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def specimens(stage, rows, archive, raster):
    index = {}
    with ZipFile(stage / "specimens.zip", "w") as z:
        for label, r in selected(rows).items():
            meta = dict(
                id=r["id"],
                entry_id=r["entry_id"],
                headword=r["headword"],
                split=r["split"],
                target=r["target"],
                exchanged_note_id=r["exchanged_note_id"],
                literal=r["literal"],
                images={},
            )
            imgs = {
                name: archive.blob(ref)
                for name, ref in (
                    ("page", r["page_png"]),
                    ("note", r["note_png"]),
                    ("exchanged_note", r["exchanged_note_png"]),
                )
            }
            imgs.update({arm: archive.blob(r["arms"][arm]["png"]) for arm in ARMS})
            imgs["linked_clause"] = png_bytes(
                raster.reply_from_page(archive.image(r["page_png"]), r["target"])
            )
            for name, b in imgs.items():
                member = f"{label}/{name}.png"
                z.writestr(ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0)), b)
                meta["images"][name] = dict(member=member, sha256=sha256(b).hexdigest())
            index[label] = meta
    return index


def check_subprocesses(directory, rows, archive):
    checked = []
    for split in ("test", "demo"):
        row = next((r for r in rows if r["split"] == split), None)
        if row is None:
            continue
        page = directory / "page.png"
        page.write_bytes(archive.blob(row["page_png"]))
        for arm in ARMS:
            note = directory / "note.png"
            note.write_bytes(
                archive.blob(
                    row["exchanged_note_png" if arm == "exchanged" else "note_png"]
                )
            )
            out = directory / f"{split}-{arm}.png"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.write_duan_commentary",
                    "--model",
                    str(MODEL),
                    "--page",
                    str(page),
                    "--note",
                    str(note),
                    "--output",
                    str(out),
                    "--arm",
                    "learned" if arm == "exchanged" else arm,
                ],
                cwd=ROOT,
                check=True,
                stdout=subprocess.PIPE,
            )
            with Image.open(out) as image:
                same_pixels(
                    image,
                    archive.image(row["arms"][arm]["png"]),
                    "External CLI differs: " + arm,
                )
            checked.append(dict(id=row["id"], arm=arm, output_sha256=sha(out)))
    return checked


def run(expected):
    seal = authenticate(expected)
    import torch
    from ilm.visual_lm import duan_page
    from scripts import write_duan_commentary as cli
    from scripts.etym import prepare_duan_commentary as data

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = cli.restore(MODEL)
    with (WORK / "scoring.lock").open("a") as lock, TemporaryDirectory(
        dir=WORK
    ) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Path(temp)
        with ZipFile(WORK / "pixels.zip") as z:
            archive = Archive(z)
            verified = verify_sources(
                data,
                duan_page,
                model,
                cli.read_answer,
                read(WORK / "emissions.json")["cases"],
                archive,
            )
            require(
                Counter(r["split"] for r in verified) == seal["notes"],
                "Freeze population counts differ",
            )
            rows = join_references(verified, data)
            metrics = assessment(rows)
            examples = specimens(stage, rows, archive, duan_page)
            with TemporaryDirectory(dir=stage) as d:
                external = check_subprocesses(Path(d), rows, archive)
            members = len(archive.used)
        with packed(stage / "scores.jsonl.gz") as f:
            for row in rows:
                f.write(line(row))
        metrics.update(
            freeze_sha256=expected,
            model_sha256=seal["model_sha256"],
            preparation_sha256=seal["preparation_sha256"],
            scorer_sha256=sha(Path(__file__)),
            rows_sha256=sha(stage / "scores.jsonl.gz"),
            specimens_sha256=sha(stage / "specimens.zip"),
            specimens=examples,
            replay=dict(
                unique_archive_members=members,
                source_notes=len(rows),
                normal_interface_predictions=3 * len(rows),
                frozen_donor_predictions=len(rows),
                external_cli=external,
            ),
        )
        save(stage / "score.json", metrics)
        names = ["scores.jsonl.gz", "specimens.zip", "score.json"]
        for name in names:
            existing = PUBLIC / name
            require(
                not existing.exists() or sha(existing) == sha(stage / name),
                "Different published scoring receipt: " + name,
            )
        for name in names:
            if not (PUBLIC / name).exists():
                (stage / name).replace(PUBLIC / name)
        print(
            json.dumps(
                {
                    k: metrics[k]
                    for k in ("test", "headword_paired", "criteria", "qualified")
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    options = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    run(options.freeze_sha256)
