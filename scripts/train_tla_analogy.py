"""Build the registered TRAIN-only Egyptian–German analogy and retrieval bank."""

from __future__ import annotations

import argparse
from dataclasses import astuple
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from scipy import sparse
from ilm.visual_lm import tla_analogical_writer as model

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/tla_analogical_writer"
WORK = ROOT / "artifacts/tla_analogical_writer"


def digest(p):
    h = sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n"
    )
    temp.replace(path)


def build(rows, palette, directory):
    """Fit native training pairs; rows expose id, component, source and target."""
    start = monotonic()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    supplied = list(rows)
    if not supplied or len(set(r.id for r in supplied)) != len(supplied):
        raise ValueError("Missing or duplicate TRAIN address")
    keys = sorted(
        {
            k
            for r in supplied
            for seq in (r.source, r.target)
            for word in seq
            for k in word
        }
    )
    for k in keys:
        if (
            len(palette[k]) != 1024
            or sha256(palette[k]).hexdigest() != k
            or not any(palette[k])
        ):
            raise ValueError("TRAIN tile bytes differ from their address")
    lookup = {k: i for i, k in enumerate(keys)}

    def convert(seq):
        return tuple(tuple(lookup[c] for c in word) for word in seq)

    bank = []
    for r in supplied:
        src = convert(r.source)
        tgt = convert(r.target)
        if not any(src) or not any(tgt):
            raise ValueError("Invalid empty parallel row")
        bank.append(model.Row(r.id, r.component, src, tgt, model.flatten(src)))
    del supplied
    retr = model.Retrieval.fit(bank)
    pairs = retr.training_pairs(bank)
    witnesses = []
    for i, j in pairs:
        a, b = bank[i], bank[j]
        sb = model.substitution(a.cells, b.cells, model.WHITE, 16)
        if sb is not None:
            tb = model.substitution(a.target, b.target, (), 8)
            if tb is not None:
                for old, new in ((i, j), (j, i)):
                    witnesses.append(model.Witness(old, new, *sb, *tb))
    output_ids = sorted({k for r in bank for word in r.target for k in word})
    with gzip.open(directory / "german_ink.bin.gz", "wb", compresslevel=6) as f:
        for k in output_ids:
            f.write(palette[keys[k]])
    sparse.save_npz(directory / "source_index.npz", retr.matrix)
    data = dict(
        native_keys=keys,
        output_ids=output_ids,
        rows=[[r.id, r.component, r.source, r.target] for r in bank],
        features=list(retr.dictionary),
        idf=retr.idf.tolist(),
        witnesses=[astuple(w) for w in witnesses],
    )
    with gzip.open(
        directory / "bank.json.gz", "wt", encoding="utf-8", compresslevel=6
    ) as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    writer = model.EgyptianWriter(
        bank, keys, {k: palette[keys[k]] for k in output_ids}, retr, witnesses
    )
    stats = dict(
        train_rows=len(bank),
        components=len(set(r.component for r in bank)),
        source_cells=sum(len(r.cells) for r in bank),
        german_cells=sum(len(model.flatten(r.target)) for r in bank),
        distinct_source_ink=len(set(r.cells for r in bank)),
        distinct_target_ink=len(writer.train_outputs),
        german_tile_classes=len(output_ids),
        source_feature_types=len(retr.dictionary),
        compared_distinct_neighbor_pairs=len(pairs),
        admitted_unordered_witness_pairs=len(witnesses) // 2,
        directed_witnesses=len(witnesses),
        directed_egyptian_substitutions=len(writer.rules),
        german_replacement_types=len(writer.shuffle),
        german_replacement_types_moved=sum(k != v for k, v in writer.shuffle.items()),
        build_seconds=monotonic() - start,
    )
    return writer, stats


def verify_resources():
    group = Path("/proc/self/cgroup").read_text().strip().split("0::")[-1]
    path = Path("/sys/fs/cgroup") / group.lstrip("/")
    quota, period = (path / "cpu.max").read_text().split()
    if (
        len(os.sched_getaffinity(0)) != 1
        or quota == "max"
        or int(quota) > int(period)
        or int((path / "memory.max").read_text()) > 5 * 2**30
        or int((path / "memory.swap.max").read_text()) != 0
    ):
        raise ValueError("Fit needs one core, at most 5 GiB and zero swap")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-sha256", required=True)
    ap.add_argument("--dev-sha256", required=True)
    ap.add_argument("--test-sha256", required=True)
    args = ap.parse_args()
    from scripts.etym import tla_translation_data as data

    evidence = ROOT / "references/evidence/tla_translation_assessment"
    pins = {}

    def pin(path, expected=None):
        path = path.resolve()
        h = digest(path)
        if expected is not None and h != expected:
            raise ValueError("Changed input: " + str(path))
        pins[str(path.relative_to(ROOT))] = h

    pin(
        ROOT / "references/tla_analogical_writer_protocol.md",
        "65ac2aff348f7da3bed77e6f85865036ab5c475cd3a1870dd204f3ade2ecffb9",
    )
    pin(
        ROOT / "references/tla_translation_assessment_protocol.md",
        "02b51deea56721fe977c2fe7d2d57b47166f31558174e76c40debaf3f54a4717",
    )
    if data.PUBLIC.name != "tla_translation_data_64":
        raise ValueError("Expected amended 64+64 source release")
    pin(
        data.AMENDMENT,
        "e28e642b47d11d5d8a799d150295947b6d78391e4126d4ce6dcb9a68e906236c",
    )
    pin(data.RECEIPT, args.source_sha256)
    receipt = json.loads(data.RECEIPT.read_bytes())
    pin(Path(data.__file__), receipt["api_sha256"])
    pin(data.PROTOCOL, receipt["protocol_sha256"])
    pin(evidence / "reservation.json", args.dev_sha256)
    pin(evidence / "test_reservation.json", args.test_sha256)
    for name in ("train.jsonl.gz", "train.ink.gz"):
        pin(data.PUBLIC / name, receipt["files"][name])
    for path in [
        Path(__file__),
        Path(model.__file__),
        ROOT / "scripts/write_tla_analogy.py",
    ]:
        pin(path)
    cgroup = verify_resources()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (MODEL / "fit.json").exists():
            raise SystemExit("Terminal fit exists")
        start = monotonic()
        start_rows = list(data.train())
        if len({r.component for r in start_rows}) != 87:
            raise ValueError("TRAIN release must contain the amended 87 components")
        palette = data.train_palette()
        writer, stats = build(start_rows, palette, MODEL)
        first = start_rows[0]
        source = data.pack(first.source, palette)
        dest = MODEL / "fit_replay"
        dest.mkdir(exist_ok=True)
        (dest / "source.png").write_bytes(source)
        output = writer.predict_all(source)
        for mode, answer in output.items():
            png = answer.pop("png")
            base = answer.pop("base_png")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.write_tla_analogy",
                    "--source",
                    str(dest / "source.png"),
                    "--mode",
                    mode,
                    "--output",
                    str(dest / (mode + ".png")),
                    "--base-output",
                    str(dest / (mode + ".base.png")),
                    "--trace",
                    str(dest / (mode + ".json")),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            if (
                png != (dest / (mode + ".png")).read_bytes()
                or base != (dest / (mode + ".base.png")).read_bytes()
                or model.compact(answer)
                != model.compact(json.loads((dest / (mode + ".json")).read_bytes()))
                or data.pack(data.read(png), palette) != png
            ):
                raise ValueError(
                    "Replayed CLI, native output or trace differs for " + mode
                )
        files = {
            n: digest(MODEL / n)
            for n in ("source_index.npz", "bank.json.gz", "german_ink.bin.gz")
        }
        info = dict(
            **stats,
            pins=pins,
            files=files,
            inference_asset_bytes=sum((MODEL / name).stat().st_size for name in files),
            fit_replay=dict(
                id=first.id, files={p.name: digest(p) for p in sorted(dest.iterdir())}
            ),
            seconds_including_replay=monotonic() - start,
            resource={
                k: (cgroup / k).read_text().strip()
                for k in (
                    "memory.peak",
                    "memory.max",
                    "memory.swap.max",
                    "memory.swap.peak",
                    "cpu.max",
                )
            },
        )
        write_json(MODEL / "fit.json", info)
        print("terminal", digest(MODEL / "fit.json"), flush=True)


if __name__ == "__main__":
    main()
