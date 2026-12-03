"""Freeze pictured-source predictions, then score the previously assessed Duan panel."""

import argparse
from collections import Counter, defaultdict
import fcntl
from functools import lru_cache
import gzip
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm.duan_visible_copy import Source
from scripts import run_duan_glyph_writer as old, score_duan_glyph_writer as prior
from scripts import write_duan_visible as cli

DEST = old.ROOT / "references/evidence/duan_visible_glyph"
PROTOCOL = old.ROOT / "references/duan_visible_glyph_protocol.md"
ARMS = ("global", "no_copy", "full", "exchanged")
PARENT = "45b8c339219a2b316aeebb512496496dba2f65a2bb64228a8f3338623f609af4"


def bindings():
    paths = [
        "ilm/visual_lm/duan_visible_copy.py",
        "scripts/write_duan_visible.py",
        "scripts/run_duan_visible.py",
        "references/duan_visible_glyph_protocol.md",
        "references/evidence/duan_spatial_ink/result.json",
        "models/duan_glyph_writer/writer.pkl",
        "models/duan_spatial_ink/frequencies.npz",
        "ilm/visual_lm/duan_writer.py",
        "ilm/spatial_ink.py",
    ]
    return {p: old.digest(old.ROOT / p) for p in paths}


def read_parent():
    if old.digest(old.PUBLIC / "freeze.json") != PARENT:
        raise ValueError("Wrong parent freeze")
    seal = json.loads((old.PUBLIC / "freeze.json").read_bytes())
    if any(old.digest(old.PUBLIC / f) != v for f, v in seal["files"].items()):
        raise ValueError("Changed parent predictions")
    return json.loads((old.PUBLIC / "emissions.json").read_bytes())["cases"]


def emit(stage, model):
    cases = read_parent()
    with ZipFile(old.PUBLIC / "pixels.zip") as inputs, ZipFile(
        stage / "pixels.zip", "w"
    ) as outputs:
        seen = set()

        @lru_cache(maxsize=None)
        def predict(image_key, mode):
            with Image.open(BytesIO(inputs.read(image_key + ".png"))) as im:
                out, trace = cli.write(model, im, mode)
            raw = old.cli.png(out)
            if prior.read_keys(raw) != tuple(trace["sequence"]):
                raise ValueError("Output pixels differ from chosen events")
            return dict(png=old.store_png(outputs, seen, raw), stop=trace["stop"])

        rows = []
        for r in cases:
            row = {
                k: r[k]
                for k in ("id", "headword", "source", "donor_source", "donor_id")
            }
            row["arms"] = {
                a: predict(
                    r["donor_source"] if a == "exchanged" else r["source"],
                    "full" if a == "exchanged" else a,
                )
                for a in ARMS
            }
            if row["arms"]["global"] != {
                k: r["arms"]["global"][k] for k in ("png", "stop")
            }:
                raise ValueError("Global greedy state disagrees with original writer")
            rows.append(row)
        old.save(stage / "emissions.json", rows)
    old.save(
        stage / "freeze.json",
        dict(
            parent=PARENT,
            bindings=bindings(),
            files={
                name: old.digest(stage / name)
                for name in ("emissions.json", "pixels.zip")
            },
        ),
    )


def score(stage, model, expected):
    if old.digest(DEST / "freeze.json") != expected:
        raise ValueError("Wrong production freeze digest")
    seal = json.loads((DEST / "freeze.json").read_bytes())
    if seal["bindings"] != bindings() or any(
        old.digest(DEST / n) != v for n, v in seal["files"].items()
    ):
        raise ValueError("Freeze mismatch")
    rows = json.loads((DEST / "emissions.json").read_bytes())
    old_rows = read_parent()
    with ZipFile(DEST / "pixels.zip") as z:
        pixels = {n[:-4]: prior.read_keys(z.read(n)) for n in z.namelist()}
    with ZipFile(old.PUBLIC / "pixels.zip") as z:
        sources = {
            r["source"]: prior.read_keys(z.read(r["source"] + ".png")) for r in rows
        }
    if len(rows) != len(old_rows) or any(
        any(r[k] != o[k] for k in ("id", "source", "donor_id", "donor_source"))
        for r, o in zip(rows, old_rows)
    ):
        raise ValueError("Source roster changed")
    links = prior.gold()
    palette = old.data.load_palette()
    head_bits = defaultdict(Counter)
    head_events = Counter()
    event_counts = Counter()
    bits = {a: Counter() for a in ARMS}
    outputs = {a: Counter() for a in ARMS}
    first = {}
    records = []
    attached = 0
    for row in rows:
        lem = sources[row["source"]]
        donor = sources[row["donor_source"]]
        refs = links.get(row["id"], [])
        attached += bool(refs)
        if refs:
            policies = [Source(model, keys, palette) for keys in (lem, donor)]
        for arm, v in row["arms"].items():
            m = "full" if arm == "exchanged" else arm
            out = pixels[v["png"]]
            actual_src = donor if arm == "exchanged" else lem
            unknown = [k for k in out if k not in model.writer.index]
            if any(k not in actual_src for k in unknown):
                raise ValueError("Greedy escaped off source")
            counts = outputs[arm]
            counts[v["stop"]] += 1
            counts["exact"] += v["stop"] == "eos" and any(
                out == t["query"] for t in refs
            )
            counts["unfamiliar_glyphs"] += len(unknown)
            counts["answers_with_unfamiliar"] += bool(unknown)
            counts["empty"] += not out
            if arm == "full":
                for label, condition in [
                    ("first_full_vs_no_copy", v != row["arms"]["no_copy"]),
                    ("first_unfamiliar", bool(unknown)),
                ]:
                    if condition and label not in first:
                        first[label] = row
            for t in refs:
                rec = policies[arm == "exchanged"].note(t["query"], palette, lem, m)
                bits[arm].update(rec["bits"])
                head_bits[row["headword"]][arm] += rec["total_bits"]
                if arm == "global":
                    event_counts.update(rec["counts"])
                    head_events[row["headword"]] += rec["counts"].total()
                records.append(dict(arm=arm, id=t["id"], clause=row["id"], **rec))
    result = {}
    for arm in ARMS:
        result[arm] = dict(
            bits_per_event=bits[arm].total() / event_counts.total(),
            macro=mean(v[arm] / head_events[h] for h, v in head_bits.items()),
            bits_per_group={k: bits[arm][k] / n for k, n in event_counts.items()},
            distinct_answers=len({r["arms"][arm]["png"] for r in rows}),
            **outputs[arm],
        )
    spatial = json.loads(cli.INK_RESULT.read_bytes())
    if not isclose(
        result["global"]["bits_per_event"],
        spatial["arms"]["global"]["new_bpe"],
        abs_tol=1e-8,
    ):
        raise ValueError("Global scores disagree with independent parent")
    if attached != 999 or sum(map(len, links.values())) * 4 != len(records):
        raise ValueError("Incomplete note score")
    passes = all(
        result["full"][k] < result[a][k]
        for a in ARMS
        if a != "full"
        for k in ("macro", "bits_per_event")
    )
    with gzip.GzipFile(str(stage / "notes.jsonl.gz"), mode="wb", mtime=0) as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
    old.save(
        stage / "score.json",
        dict(
            freeze=expected,
            clauses=len(rows),
            attached=attached,
            heads=len(head_bits),
            counts=event_counts,
            arms=result,
            source_benefit=passes,
            specimens=first,
        ),
    )
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("emit", "score"))
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    if args.operation == "score" and not args.freeze_sha256:
        parser.error("Scoring requires the frozen emission SHA-256")
    lockdir = old.ROOT / "artifacts/duan_visible_glyph"
    lockdir.mkdir(parents=True, exist_ok=True)
    with (lockdir / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (
            args.operation == "emit"
            and DEST.exists()
            or args.operation == "score"
            and (DEST / "score.json").exists()
        ):
            raise FileExistsError("Preserving the existing run")
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            model = cli.restore()
            if args.operation == "emit":
                emit(stage, model)
                stage.rename(DEST)
                print("Freeze", old.digest(DEST / "freeze.json"))
            else:
                score(stage, model, args.freeze_sha256)
                for name in ("notes.jsonl.gz", "score.json"):
                    (stage / name).replace(DEST / name)


if __name__ == "__main__":
    main()
