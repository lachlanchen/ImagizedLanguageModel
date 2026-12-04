"""Release both cohorts of source-only block translations and the original control pixels."""

import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch

from ilm.visual_lm.translation_memory import TranslationMemory
from ilm.visual_lm.translation_writer import Translator
from scripts import write_visual_translation as previous
from scripts.freeze_visual_usage import Archive, digest, save
from scripts.write_visual_usage import ROOT, native, open_png

EVIDENCE = ROOT / "references/evidence"
OLD = EVIDENCE / "visual_sentence_translation"
OLD_SHA = "edcfc915ab72a2b8550a4bef0b8fbc8eb05c4c668e854ab0cc4d51f8a793633c"
FRESH = EVIDENCE / "fresh_translation_sources"
RESERVATION = EVIDENCE / "visual_ordered_translation_assessment/reservation.json"
MODEL = ROOT / "models/visual_block_translation"
OUT = EVIDENCE / "visual_ordered_translation"
WORK = ROOT / "artifacts/visual_ordered_translation"


def read(path):
    return json.loads(path.read_bytes())


def release_bindings(fit_sha, prep_sha, roster_sha):
    pins = {}

    def pin(path, expected=None):
        key = str(path.relative_to(ROOT))
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Changed release input {key}")
        pins[key] = actual
        return actual

    def pin_children(directory, files):
        for name, h in files.items():
            if Path(name).name != name:
                raise ValueError(f"Invalid child asset {name}")
            pin(directory / name, h)

    pin(MODEL / "fit.json", fit_sha)
    files = read(MODEL / "fit.json")["files"]
    if (
        not {
            "codec.safetensors",
            "predictor.safetensors",
            "codec_fit.json",
            "architecture.json",
            "ink.bin.gz",
            "output.json",
        }
        <= files.keys()
    ):
        raise ValueError("Missing terminal weights")
    pin_children(MODEL, files)
    pin(FRESH / "preparation.json", prep_sha)
    pin(FRESH / "sources.jsonl")
    pin(FRESH / "sources.zip")
    pin(RESERVATION, roster_sha)
    pin(OLD / "freeze.json", OLD_SHA)
    old = read(OLD / "freeze.json")
    # Authenticate all old parent models and retrieval surfaces from their original release.
    for key, h in old["bindings"].items():
        pin(ROOT / key, h)
    pin_children(OLD, old["files"])
    for path in (
        Path(__file__).resolve(),
        ROOT / "scripts/etym/fresh_translation_sources.py",
        ROOT / "ilm/visual_lm/ordered_block_translation.py",
        ROOT / "scripts/write_visual_block_translation.py",
        ROOT / "references/visual_block_translation_protocol.md",
        ROOT / "references/ordered_visual_translation_release_protocol.md",
        ROOT / "references/visual_ordered_translation_assessment_protocol.md",
    ):
        pin(path)
    return pins


def validate_answer(raw, stop, length):
    if not isinstance(raw, bytes) or not isinstance(length, int):
        raise ValueError("Expected native PNG bytes and integer length")
    if (
        stop not in {"eos", "cap"}
        or not 0 <= length <= 192
        or stop == "cap"
        and length != 192
    ):
        raise ValueError("Invalid native end or length")
    im = open_png(raw)
    if im.mode != "L" or im.height != 32:
        raise ValueError("Invalid glyph strip")
    if length:
        if len(native(raw)[0]) != length:
            raise ValueError("Ink length differs from trace")
    elif im.width != 1 or im.getextrema() != (255, 255):
        raise ValueError("Invalid empty answer")


def controls(old_runtime, memory, raw):
    state = old_runtime.condition(raw)
    result = {}
    for name, mode in (("genuine_free", "free"), ("hybrid", "hybrid")):
        output, stop, length, trace = previous.answer_conditioned(
            old_runtime, memory, state, mode
        )
        result[name] = (output, dict(stop=stop, length=length, **trace))
    return result


def archived_controls(row, image_zip):
    result = {}
    for name in ("genuine_free", "hybrid"):
        meta = dict(row["arms"][name])
        key = meta.pop("png")
        raw = image_zip.read(key + ".png")
        if sha256(raw).hexdigest() != key:
            raise ValueError("Original control image digest differs")
        result[name] = (raw, meta)
    return result


def put_image(db, raw):
    key = sha256(raw).hexdigest()
    db.execute("INSERT OR IGNORE INTO images VALUES(?,?)", (key, raw))
    return key


def produce_one(db, cohort, source, writer, control_fn):
    key = sha256(source.png).hexdigest()
    saved = db.execute(
        "SELECT row FROM cases WHERE cohort=? AND id=?", (cohort, source.id)
    ).fetchone()
    if saved:
        row = json.loads(saved[0])
        if (row["source"], row["domain"], row["component"]) != (
            key,
            source.domain,
            source.component,
        ):
            raise ValueError("Source differs on resume")
        return row
    new = writer.generate(source.png)
    vectors = np.asarray(new["blocks"])
    if (
        vectors.dtype != np.float32
        or vectors.ndim != 2
        or not 0 < len(vectors) <= 49
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Invalid continuous block trace")
    arms = control_fn(source)
    arms["ordered"] = (
        new["png"],
        dict(stop=new["stop"], length=new["length"], block_count=len(vectors)),
    )
    with db:
        row = dict(
            id=source.id,
            domain=source.domain,
            component=source.component,
            source=put_image(db, source.png),
            arms={},
        )
        for name, (raw, meta) in arms.items():
            validate_answer(raw, meta["stop"], meta["length"])
            row["arms"][name] = dict(**meta, png=put_image(db, raw))
        payload = BytesIO()
        np.save(payload, vectors, allow_pickle=False)
        db.execute(
            "INSERT INTO cases VALUES (?,?,?,?)",
            (cohort, source.id, json.dumps(row), payload.getvalue()),
        )
    return row


def materialize(db, cohort, rows, stage, prefix):
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError("Duplicate source id")
        ids.add(row["id"])
        groups[row["domain"]].append(row)
    if not groups or any(len(g) < 2 for g in groups.values()):
        raise ValueError("Source exchange needs at least two inputs per domain")
    for members in groups.values():
        for i, row in enumerate(members):
            donor = members[(i + 1) % len(members)]
            row["arms"]["exchanged"] = dict(
                **donor["arms"]["ordered"], donor_id=donor["id"]
            )
    blocks = []
    offsets = [0]
    with ZipFile(stage / (prefix + "pixels.zip"), "w") as f:
        archive = Archive(f)
        for row in rows:
            for image_sha in [row["source"], *(a["png"] for a in row["arms"].values())]:
                if image_sha not in archive.seen:
                    (raw,) = db.execute(
                        "SELECT bytes FROM images WHERE digest=?", (image_sha,)
                    ).fetchone()
                    if archive.put(raw) != image_sha:
                        raise ValueError("Saved image failed verification")
            (data,) = db.execute(
                "SELECT blocks FROM cases WHERE cohort=? AND id=?", (cohort, row["id"])
            ).fetchone()
            block = np.load(BytesIO(data), allow_pickle=False)
            if len(block) != row["arms"]["ordered"]["block_count"]:
                raise ValueError("Block count failed verification")
            blocks.append(block)
            offsets.append(offsets[-1] + len(block))
    np.savez(
        stage / (prefix + "ordered_states.npz"),
        offsets=np.asarray(offsets, dtype=np.int64),
        blocks=np.concatenate(blocks),
    )
    save(stage / (prefix + "emissions.json"), dict(cases=rows))


@torch.inference_mode()
def freeze(fit_sha, prep_sha, roster_sha):
    from ilm.visual_lm.ordered_block_translation import BlockTranslator
    from scripts.etym import fresh_translation_sources as fresh
    from scripts.etym import visual_translation_partition as internal

    pins = release_bindings(fit_sha, prep_sha, roster_sha)
    if not OUT.exists():
        writer = BlockTranslator.load(MODEL)
        old_runtime = Translator.load(previous.MODEL / "genuine")
        memory = TranslationMemory.load(previous.BANK)
        fingerprint = sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
        start = monotonic()
        with closing(
            sqlite3.connect(WORK / (fingerprint + ".sqlite"))
        ) as db, TemporaryDirectory(dir=OUT.parent) as temp:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS cases(cohort TEXT,id TEXT,row TEXT,blocks BLOB,PRIMARY KEY(cohort,id));
                CREATE TABLE IF NOT EXISTS images(digest TEXT PRIMARY KEY,bytes BLOB);
            """)
            stage = Path(temp) / "release"
            stage.mkdir()
            sources = list(fresh.inputs())
            roster = [
                json.loads(line)
                for line in (FRESH / "sources.jsonl").read_bytes().splitlines()
            ]
            if [
                (s.id, s.domain, s.component, sha256(s.png).hexdigest())
                for s in sources
            ] != [
                (r["id"], r["domain"], r["component"], r["png_sha256"]) for r in roster
            ]:
                raise ValueError("External source loader and public roster differ")

            def old_on_external(s):
                return controls(old_runtime, memory, s.png)

            rows = [
                produce_one(db, "fresh", s, writer, old_on_external) for s in sources
            ]
            materialize(db, "fresh", rows, stage, "")
            internal_sources = list(internal.inputs())
            original = read(OLD / "emissions.json")["cases"]
            if len(original) != 256 or [s.id for s in internal_sources] != [
                r["id"] for r in original
            ]:
                raise ValueError("Incomplete or reordered internal cohort")
            known = {r["id"]: r for r in original}
            with ZipFile(OLD / "pixels.zip") as old_images:

                def old_on_internal(s):
                    row = known[s.id]
                    if sha256(s.png).hexdigest() != row["source"]:
                        raise ValueError("Changed internal source")
                    return archived_controls(row, old_images)

                old_rows = [
                    produce_one(db, "internal", s, writer, old_on_internal)
                    for s in internal_sources
                ]
            materialize(db, "internal", old_rows, stage, "internal_")
            files = {p.name: digest(p) for p in sorted(stage.iterdir())}
            save(
                stage / "freeze.json",
                dict(
                    files=files,
                    bindings=pins,
                    source_count=len(rows),
                    internal_count=len(old_rows),
                    device="cpu",
                    threads=1,
                    seconds=monotonic() - start,
                ),
            )
            stage.rename(OUT)
    receipt = read(OUT / "freeze.json")
    expected = {
        prefix + name
        for prefix in ("", "internal_")
        for name in ("emissions.json", "pixels.zip", "ordered_states.npz")
    }
    if (
        receipt["bindings"] != pins
        or set(receipt["files"]) != expected
        or any(digest(OUT / n) != h for n, h in receipt["files"].items())
    ):
        raise ValueError("Release failed recheck")
    print("Verified release", digest(OUT / "freeze.json"), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "preparation", "reservation"):
        args.add_argument("--" + name + "-sha256", required=True)
    options = args.parse_args()
    torch.set_num_threads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(
            options.fit_sha256, options.preparation_sha256, options.reservation_sha256
        )
