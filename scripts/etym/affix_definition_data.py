"""Verified derivative FIT and source iterators with a dual-release reference join."""

import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "references/evidence/affix_definition_data"
PRIVATE = ROOT / "artifacts/affix_definition_data"
RECEIPT = PUBLIC / "preparation.json"
PREPARATION_SHA256 = "0d3ab9c2bd81e13a13923ebc5ea8a5dbd58639430601f89d956fe5d7019f1dc6"
NATIVE = PUBLIC.with_name("visual_derivative")
QWEN = PUBLIC.with_name("visual_derivative_qwen")
RESERVATION = PUBLIC.with_name("visual_derivative_assessment") / "reservation.json"
SPLITS = ("dev", "test")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    state = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            state.update(chunk)
    return state.hexdigest()


def read(path, pin):
    raw = path.read_bytes()
    check(digest(raw) == pin, "Wrong digest for " + path.name)
    return json.loads(raw)


def records(path, pin):
    check(sha(path) == pin, "Wrong digest for " + path.name)
    with gzip.open(path, "rt", encoding="utf8") as fh:
        yield from map(json.loads, fh)


def manifest():
    return read(RECEIPT, PREPARATION_SHA256)


def train():
    name = "fit.jsonl.gz"
    yield from records(PUBLIC / name, manifest()["files"][name])


def inputs(split):
    check(split in SPLITS, "Unknown held split")
    name = split + ".sources.jsonl.gz"
    yield from records(PUBLIC / name, manifest()["files"][name])


def validate_release(folder, pin, required, bound):
    seal = read(folder / "freeze.json", pin)
    check(required <= seal["files"].keys(), "Missing release files")
    for name, expected in seal["files"].items():
        p = (folder / name).resolve()
        check(p.is_relative_to(folder) and sha(p) == expected, "Changed output " + name)
    for p, h in bound.items():
        check(seal["bindings"].get(str(p.relative_to(ROOT))) == h, "Unbound " + p.name)
    for name, h in seal["bindings"].items():
        p = (ROOT / name).resolve()
        check(p.is_relative_to(ROOT) and sha(p) == h, "Changed binding " + name)
    return seal


def authenticate(native_sha256, qwen_sha256):
    manifest()
    bound = {RECEIPT: PREPARATION_SHA256, RESERVATION: sha(RESERVATION)}
    need = {
        s + suffix for s in SPLITS for suffix in (".emissions.jsonl.gz", ".pixels.zip")
    }
    native = validate_release(NATIVE, native_sha256, need, bound)
    validate_release(
        QWEN,
        qwen_sha256,
        {"responses.json", "pixels.zip", "raw.zip", "cost.json"},
        bound | {NATIVE / "freeze.json": native_sha256},
    )
    for split in SPLITS:
        name = split + ".emissions.jsonl.gz"
        with ZipFile(NATIVE / (split + ".pixels.zip")) as images:
            for src, row in zip(
                inputs(split),
                records(NATIVE / name, native["files"][name]),
                strict=True,
            ):
                check(
                    (src["id"], src["group"], src["source"])
                    == (row["id"], row["group"], row["source"]),
                    "Wrong native order or source",
                )
                check(bool(row["arms"]), "Missing native outputs")
                for h in {src["source"], *(arm["png"] for arm in row["arms"].values())}:
                    check(digest(images.read(h + ".png")) == h, "Wrong native image")
    panel = json.loads(RESERVATION.read_bytes())["cases"]
    answers = json.loads((QWEN / "responses.json").read_bytes())["cases"]
    with ZipFile(QWEN / "raw.zip") as raw, ZipFile(QWEN / "pixels.zip") as images:
        for src, row in zip(
            (r for s in SPLITS for r in panel[s]), answers, strict=True
        ):
            check(
                all(src[k] == row[k] for k in ("id", "group", "source", "split")),
                "Wrong Qwen panel",
            )
            for k in ("source", "png"):
                h = row[k]
                check(digest(images.read(h + ".png")) == h, "Wrong Qwen PNG")
            check(
                raw.read(row["utf8_member"]).decode() == row["text"], "Wrong Qwen text"
            )
            check(
                digest(raw.read(row["http_member"])) == row["http_sha256"],
                "Wrong Qwen HTTP body",
            )


def references(split, native_sha256, qwen_sha256):
    """Return all authentic distinct alternatives and their WordNet offsets in source order."""
    check(split in SPLITS, "Unknown held split")
    authenticate(native_sha256, qwen_sha256)
    name = split + ".references.jsonl.gz"
    for src, ref in zip(
        inputs(split), records(PRIVATE / name, manifest()["private"][name]), strict=True
    ):
        check(src["id"] == ref["id"] and ref["definitions"], "Detached definitions")
        yield src | ref
