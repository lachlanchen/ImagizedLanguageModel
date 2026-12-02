"""Fit the registered ASSET optical rewrite and freeze ungraded development panels."""

import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import defaultdict
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

from PIL import Image
import torch

from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.optical_rewrite import OpticalRewrite, OpticalVotes, member, optical_words
from ilm.visual_lm.reason_passage import PassageReader
from scripts.natural_reason_data import FONTS, QUESTION, ROOT, digest, page, runs, word
from scripts.paired_visual_reasons import examples, label_file

NAME = "grounded_optical_rewrite"
DATA = ROOT / "data/asset_valid"
MODEL = ROOT / "models" / NAME / "rules.zip"
RECEIPTS = ROOT / "references/evidence" / NAME
WORK = ROOT / "artifacts" / NAME
READER = ROOT / "models/visual_reason_passage/contextual.npz"
PROTOCOL = ROOT / "references/grounded_optical_rewrite_protocol.md"
HEX = lambda b: sha256(b).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def as_png(image):
    with BytesIO() as stream:
        image.save(stream, format="PNG", compress_level=1)
        return stream.getvalue()


def raster(blob):
    with Image.open(BytesIO(blob)) as image:
        if image.format != "PNG" or image.mode != "L":
            raise ValueError("Expected a grayscale PNG")
        return image.copy()


class Pictures:
    def __init__(self, archive):
        self.archive = archive
        self.hashes = {}

    def put(self, name, blob):
        if name in self.hashes:
            raise ValueError(f"Duplicate image {name}")
        member(self.archive, name, blob)
        self.hashes[name] = HEX(blob)
        return name


def dataset():
    pinned = load_json(RECEIPTS / "upstream.json")
    assert pinned["commit"] == "9d659040d0d8942dbc4cd65cf357563b43fd9ab4"
    original = "asset.valid.orig"
    refs = [f"asset.valid.simp.{i}" for i in range(10)]
    assert set(pinned["files"]) == {"LICENSE", original, *refs}
    for name, record in pinned["files"].items():
        if digest(DATA / name) != record["sha256"]:
            raise ValueError(f"Pinned ASSET file differs: {name}")
    sources = (DATA / original).read_text().splitlines()
    references = [(DATA / r).read_text().splitlines() for r in refs]
    assert len(sources) == 2000 and all(len(r) == len(sources) for r in references)
    groups = defaultdict(list)
    for i, source in enumerate(sources):
        key = " ".join(source.casefold().split())
        groups[HEX(("ink-rewrite-1|" + key).encode())].append(i)
    order = sorted(groups)
    cut = 4 * len(order) // 5
    rows = [(g, i) for g in order[cut:] for i in groups[g]]
    split = dict(training=order[:cut], held=order[cut:], row_indices=dict(groups),
                 unselected=[i for _, i in rows[:24]])
    return sources, references, split, rows


def bindings():
    paths = [Path(__file__).resolve(), PROTOCOL, READER, label_file("development"),
             RECEIPTS / "upstream.json", ROOT / "ilm/visual_lm/optical_rewrite.py",
             ROOT / "ilm/visual_lm/natural_reason.py", ROOT / "ilm/visual_lm/reason_passage.py",
             ROOT / "scripts/natural_reason_data.py", ROOT / "scripts/paired_visual_reasons.py",
             ROOT / "scripts/etym/dictionary_parts.py", ROOT / "scripts/etym/dictionary_stream.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def fit(tmp, sources, references, split):
    votes = OpticalVotes()
    spellings = defaultdict(set)
    start = time.monotonic()
    with ZipFile(tmp / "training.zip", "w") as archive:
        pics = Pictures(archive)

        def training_image(name, text):
            expected = runs(text)
            blob = as_png(picture(expected))
            pics.put(name, blob)
            observed = optical_words(raster(blob))
            if observed != expected or len(observed) != len(text.split()):
                raise ValueError(f"Training raster changed visible word boundaries: {name}")
            for ink, token in zip(observed, text.split(), strict=True):
                spellings[ink].add(token)
            return observed

        for rank, group in enumerate(split["training"], 1):
            for i in split["row_indices"][group]:
                src = training_image(f"{i}/source.png", sources[i])
                for j, ref in enumerate(references):
                    dst = training_image(f"{i}/ref-{j}.png", ref[i])
                    votes.observe(group, src, dst)
            if rank % 400 == 0:
                print(f"Aligned {rank} training groups", flush=True)
    assert votes.alignments == 10 * sum(len(split["row_indices"][g]) for g in split["training"])
    count = votes.save(tmp / "rules.zip")
    restored = OpticalRewrite(tmp / "rules.zip")
    targets = {w for replacement in restored.rules.values() for w in replacement}
    write_json(tmp / "readback.json", {HEX(w): sorted(spellings[w]) for w in sorted(targets)})
    write_json(tmp / "training_pixels.json", pics.hashes)
    # Keep every eligible alternative's group membership for an independent vote recount.
    ids = {w: HEX(w) for w in votes.pool}
    alternatives = [
        [[ids[w] for w in old], [ids[w] for w in new], sorted(support)]
        for old, choices in votes.groups.items() for new, support in choices.items()
    ]
    write_json(tmp / "votes.json", alternatives)
    private = {file: file_hash(tmp / file) for file in
               ("readback.json", "training.zip", "training_pixels.json", "votes.json")}
    receipt = dict(training_groups=len(split["training"]), alignments=votes.alignments,
                   eligible_patterns=len(votes.groups), eligible_replacements=len(alternatives),
                   group_votes=sum(len(row[2]) for row in alternatives), admitted_rules=count,
                   training_pngs=len(pics.hashes), seconds=time.monotonic()-start,
                   rules=digest(tmp / "rules.zip"), private=private,
                   upstream=digest(RECEIPTS / "upstream.json"), split=digest(WORK / "split.json"),
                   rendering_font=digest(FONTS[0]))
    write_json(tmp / "fit.json", receipt)
    for file in private:
        (tmp / file).replace(WORK / file)
    (tmp / "rules.zip").replace(MODEL)
    (tmp / "fit.json").replace(RECEIPTS / "fit.json")
    return receipt


class Panel:
    def __init__(self, pics, model, target_names):
        self.pics = pics
        self.model = model
        self.target_names = target_names
        self.entries = []
        self.ids = set()

    def compare(self, key, page_name, source, baseline, baseline_arm, **context):
        # Both inference paths receive the same frozen pixels. Readback starts afterwards.
        base_img = raster(baseline)
        revised, edits = self.model.rewrite(base_img)
        after = as_png(revised)
        local = defaultdict(set)
        for token in source.split():
            local[word(token)].add(token)
        choices, arms = {}, {}
        for arm, blob in ((baseline_arm, baseline), ("rewrite", after)):
            name = self.pics.put(f"{key}/{arm}.png", blob)
            image_hash = self.pics.hashes[name]
            identifier = HEX(("optical-panel-1|" + key + "|" + image_hash).encode())[:20]
            words = optical_words(raster(blob))
            tokens = []
            for w in words:
                names = set(local.get(w, ())) | set(self.target_names.get(HEX(w), ()))
                if len(names) != 1:
                    raise ValueError(f"Ambiguous or unknown printed word in {key}: {names}")
                tokens.append(next(iter(names)))
            answer = " ".join(tokens)
            if runs(answer) != words:
                raise ValueError("Readback does not recover emitted ink")
            if identifier in self.ids and choices.get(identifier) != answer:
                raise ValueError("Opaque identifier collision")
            self.ids.add(identifier)
            choices[identifier] = answer
            arms[arm] = dict(id=identifier, member=name, words=len(words))
        changed = after != baseline
        assert changed == bool(edits)
        self.entries.append(dict(case=key, source=page_name, arms=arms,
                                 edits=edits, changed=changed))
        blind = dict(case=key, source=source, **context, choices=dict(sorted(choices.items())))
        return blind, changed


def evaluate(tmp, sources, held, split, fit_record, start):
    expected = load_json(ROOT / "references/evidence/visual_reason_passage_v1/fit.json")
    assert digest(READER) == expected["arms"]["contextual"]
    reader = PassageReader(READER)
    model = OpticalRewrite(MODEL)
    chosen, unselected, etym = [], [], []
    changed = 0
    with ZipFile(tmp / "emissions.zip", "w") as archive:
        pics = Pictures(archive)
        panel = Panel(pics, model, load_json(WORK / "readback.json"))
        for rank, (group, i) in enumerate(held):
            key = f"encyclopedia/{rank:03d}"
            src = sources[i]
            blob = as_png(picture(runs(src)))
            name = pics.put(key + "/page.png", blob)
            b, edit = panel.compare(key, name, src, blob, "copy")
            assert runs(src) == optical_words(raster(blob))
            panel.entries[-1].update(group=group, upstream_row=i)
            changed += edit
            if edit and len(chosen) < 24:
                chosen.append(b)
            if i in split["unselected"]:
                unselected.append(b)
        question = as_png(picture(runs(QUESTION)))
        pics.put("etymology/question.png", question)
        pair_revisions = []
        for i, (orig, edited, _) in enumerate(examples("development")):
            changes = []
            for ver, row in (("original", orig), ("edited", edited)):
                key = f"etymology/{i:02d}/{ver}"
                blob = as_png(page(row))
                name = pics.put(key + "/page.png", blob)
                selected, interval = reader.answer(raster(blob), raster(question))
                selector_png = as_png(picture(selected))
                assert selected == optical_words(raster(selector_png))
                b, edit = panel.compare(key, name, row["source"], selector_png, "contextual",
                                        head=row["head"], version=ver, question=QUESTION)
                panel.entries[-1].update(interval=list(map(int, interval)),
                                          original_source_sha=orig["source_sha"])
                etym.append(b)
                changes.append(edit)
            pair_revisions.append(sum(changes))
    assert len(etym) == 16 and len(unselected) == 24 and len(chosen) == min(24, changed)
    blind = dict(encyclopedia_changed=chosen, encyclopedia_unselected=unselected, etymology=etym)
    write_json(tmp / "blind.json", blind)
    write_json(tmp / "ledger.json", panel.entries)
    write_json(tmp / "pixels.json", pics.hashes)
    ns = len(held)
    stats = dict(held_groups=len(split["held"]), held_sentences=ns, changed=changed,
                 unchanged=ns-changed, coverage=changed/ns, changed_panel=len(chosen),
                 unselected_panel=len(unselected),
                 unselected_changed=sum(len(b["choices"]) > 1 for b in unselected),
                 panel_overlap=len({b["case"] for b in chosen} & {b["case"] for b in unselected}),
                 etymology_pairs=len(pair_revisions), etymology_pages=len(etym),
                 etymology_revised=sum(pair_revisions), etymology_pairs_with_revision=sum(
                     n > 0 for n in pair_revisions), etymology_arm_outputs=2*len(etym),
                 eval_pngs=len(pics.hashes), eval_emissions=2*(ns+len(etym)))
    artifacts = {file: file_hash(tmp / file) for file in
                 ("blind.json", "ledger.json", "emissions.zip", "pixels.json")}
    result = dict(**stats, fit=digest(RECEIPTS / "fit.json"), rules=fit_record["rules"],
                  artifacts=artifacts, archive_root=str(WORK.relative_to(ROOT)),
                  bindings=bindings(), assessment="pending", max_cpu_threads=2,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  run_seconds=time.monotonic()-start)
    write_json(tmp / "result.json", result)
    for file in artifacts:
        (tmp / file).replace(WORK / file)
    (tmp / "result.json").replace(RECEIPTS / "result.json")
    print(json.dumps(stats, indent=2), flush=True)


def run():
    if (RECEIPTS / "result.json").exists():
        raise FileExistsError("The frozen evaluation already exists")
    start = time.monotonic()
    sources, references, split, held = dataset()
    # The coverage panel is committed to disk before fitting or evaluating a sentence.
    split_file = WORK / "split.json"
    with TemporaryDirectory(dir=WORK) as temp:
        tmp = Path(temp)
        if split_file.exists():
            assert load_json(split_file) == split
        else:
            write_json(tmp / "split.json", split)
            (tmp / "split.json").replace(split_file)
        fit_file = RECEIPTS / "fit.json"
        if fit_file.exists():
            receipt = load_json(fit_file)
            assert receipt["rules"] == digest(MODEL) and receipt["split"] == digest(split_file)
            assert receipt["upstream"] == digest(RECEIPTS / "upstream.json")
            for name, checksum in receipt["private"].items():
                assert file_hash(WORK / name) == checksum
        else:
            receipt = fit(tmp, sources, references, split)
        evaluate(tmp, sources, held, split, receipt, start)


if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for directory in (WORK, RECEIPTS, MODEL.parent):
        directory.mkdir(parents=True, exist_ok=True)
    lock = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
    finally:
        os.close(lock)
