"""Freeze the native writers on both source-only derivative rosters."""
import argparse
import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile

import torch

from ilm import derivative_ink as ink
from ilm.derivative_mask_writer import Writer
from ilm.derivational_definition_baseline import Baseline
from scripts.etym import affix_definition_data as data


ROOT = data.ROOT
ASSESSMENT = data.RESERVATION.parent
MASK = ROOT / "models/derivative_mask_writer"
BASELINE = ROOT / "models/derivational_definition_baseline"


def digest(raw):
    return sha256(raw).hexdigest()


def verified(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Release binding failed for {path}")
    return raw


def native_bindings(mask_sha, baseline_sha, data_sha, reservation_sha, requests_sha):
    pins = {}

    def bind(path, expected):
        raw = verified(path, expected)
        pins[str(path.relative_to(ROOT))] = expected
        return raw

    for model, pin in ((MASK, mask_sha), (BASELINE, baseline_sha)):
        fit = json.loads(bind(model / "fit.json", pin))
        for name, value in fit["files"].items():
            bind(model / name, value)
        for name, value in fit.get("bindings", {}).items():
            bind(ROOT / name, value)
    source = json.loads(bind(data.RECEIPT, data_sha))
    reservation = json.loads(bind(data.RESERVATION, reservation_sha))
    if reservation["preparation_sha256"] != data_sha:
        raise ValueError("Assessment reserved another source release")
    for name, value in source["files"].items():
        bind(data.RECEIPT.parent / name, value)
    for name, value in reservation["bindings"].items():
        bind(ROOT / name, value)
    bind(data.QWEN / "requests.json", requests_sha)
    for path in (
        Path(__file__).resolve(),
        ROOT / "ilm/derivational_definition_baseline.py",
        ROOT / "ilm/derivative_mask_writer.py",
        ROOT / "ilm/derivative_ink.py",
    ):
        pins[str(path.relative_to(ROOT))] = digest(path.read_bytes())
    return pins


def register_output(value, put, known):
    raw = value["png"]
    text = ink.read_answer(raw)
    if (value.get("text", text) != text or ink.answer(text) != raw):
        raise ValueError("Native word or byte readback failed")
    return dict(value, png=put(raw), text=text, producer_length=value["length"],
                length=len(text.split()), verbatim_train=text in known)


def freeze_split(stage, split, masked, editor, known):
    roster = ASSESSMENT / (split + ".sources.jsonl.gz")
    rows = []
    seen = set()
    name = split + ".pixels.zip"
    with ZipFile(stage / name, "w") as images, gzip.open(roster, "rt") as addresses:
        def put(raw):
            key = digest(raw)
            if key not in seen:
                images.writestr(key + ".png", raw)
                seen.add(key)
            return key

        for src, line in zip(data.inputs(split), addresses, strict=True):
            addr = json.loads(line)
            if any(src[k] != addr[k] for k in ("id", "group", "source")):
                raise ValueError("Changed input or order")
            page = ink.source(*(src[k] for k in ink.FIELDS))
            if put(page) != src["source"]:
                raise ValueError("Original request PNG mismatch")
            start = time.perf_counter()
            prediction = masked.predict(page)
            neural_seconds = time.perf_counter() - start
            start = time.perf_counter()
            controls = editor.predict_all(page)
            control_seconds = time.perf_counter() - start
            base_text = ink.read_source(page)["base_gloss"]
            base = dict(text=base_text, png=ink.answer(base_text), length=len(base_text.split()), stop="eos")
            outputs = dict(masked=prediction, edit=controls["transfer"], nearest=controls["nearest"], base=base)
            row = dict(addr, arms={k: register_output(v, put, known) for k, v in outputs.items()},
                       masked_seconds=neural_seconds, both_control_seconds=control_seconds)
            rows.append(row)
    by_id = {row["id"]: row for row in rows}
    for row in rows:
        donor = by_id[row["donor_id"]]
        if donor["group"] == row["group"]:
            raise ValueError("Same-family exchange")
        row["arms"]["exchanged"] = donor["arms"]["masked"]
    with ZipFile(stage / name) as images:
        for key in seen:
            if digest(images.read(key + ".png")) != key:
                raise ValueError("Wrong archived native image")
    ledger = b"".join(json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n" for row in rows)
    (stage / (split + ".emissions.jsonl.gz")).write_bytes(gzip.compress(ledger, mtime=0))
    return dict(rows=len(rows), families=len({r["group"] for r in rows}), images=len(seen))


def freeze(args):
    pins = native_bindings(args.mask_sha, args.baseline_sha, args.data_sha, args.reservation_sha, args.requests_sha)
    if data.NATIVE.exists():
        raise FileExistsError(data.NATIVE)
    torch.set_num_threads(1)
    start = time.perf_counter()
    masked = Writer.load(MASK)
    mask_load = time.perf_counter() - start
    start = time.perf_counter()
    editor = Baseline.load(BASELINE)
    edit_load = time.perf_counter() - start
    known = {definition for row in data.train() for definition in row["definitions"]}
    with tempfile.TemporaryDirectory(dir=data.NATIVE.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        counts = {split: freeze_split(stage, split, masked, editor, known) for split in ("dev", "test")}
        files = {p.name: digest(p.read_bytes()) for p in sorted(stage.iterdir())}
        receipt = dict(bindings=pins, files=files, counts=counts,
                       restore_seconds=dict(masked=mask_load, baseline=edit_load))
        (stage / "freeze.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(data.NATIVE)
    print(digest((data.NATIVE / "freeze.json").read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mask", "baseline", "data", "reservation", "requests"):
        parser.add_argument("--" + name + "-sha", required=True)
    args = parser.parse_args()
    with (ROOT / "artifacts/derivative-native-freeze.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(args)
