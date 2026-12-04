"""Additional source strips in the old TLA held components and freeze-bound references."""

import json
from pathlib import Path
from zipfile import ZipFile

from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
PUBLIC = ROOT / "references/evidence/tla_glossary_translation_data"
PRIVATE = ROOT / "artifacts/tla_glossary_translation_data"
PROTOCOL = ROOT / "references/tla_glossary_translation_data_protocol.md"
RECEIPT = PUBLIC / "preparation.json"
SPLITS = ("dev", "test")
REQUIRED = {"emissions.json", "pixels.zip", "test_emissions.json", "test_pixels.zip"}


def checked(split, suffix, private=False):
    native.check(split in SPLITS, "Unknown Egyptian translation split")
    info = json.loads(RECEIPT.read_bytes())
    native.check(
        info["api_sha256"] == native.file_hash(__file__)
        and info["codec_sha256"] == native.file_hash(native.__file__)
        and info["protocol_sha256"] == native.file_hash(PROTOCOL),
        "Changed data contract",
    )
    name = split + "." + suffix
    path = (PRIVATE if private else PUBLIC) / name
    native.check(native.file_hash(path) == info["files"][name], "Changed " + name)
    return path


def inputs(split):
    with ZipFile(checked(split, "sources.zip")) as archive:
        for r in native.records(checked(split, "sources.jsonl.gz")):
            seq = native.words(r["source"])
            raw = archive.read(r["member"])
            native.check(
                native.H(raw) == r["png_sha256"] and native.read(raw) == seq,
                "Source image does not match its address",
            )
            yield native.Source(
                r["id"],
                seq,
                raw,
                r["component"],
                r["corpus"],
                r["row"],
                r["source_text"],
            )


def authenticate(freeze_path, freeze_sha256):
    path = Path(freeze_path)
    native.check(
        native.file_hash(path) == freeze_sha256, "External joint release digest differs"
    )
    seal = json.loads(path.read_bytes())
    native.check(
        seal["bindings"].get(str(RECEIPT.relative_to(ROOT)))
        == native.file_hash(RECEIPT),
        "Joint release does not bind this preparation",
    )
    native.check(
        REQUIRED <= seal["files"].keys(),
        "Both emission ledgers and PNG archives required",
    )
    for name, pin in seal["files"].items():
        member = path.parent / name
        native.check(
            member.resolve().is_relative_to(path.parent.resolve())
            and native.file_hash(member) == pin,
            "Joint release content differs",
        )


def references(split, *, freeze_path, freeze_sha256):
    authenticate(freeze_path, freeze_sha256)
    sources = native.records(checked(split, "sources.jsonl.gz"))
    labels = native.records(checked(split, "references.jsonl.gz", private=True))
    for src, row in zip(sources, labels, strict=True):
        native.check(
            src["id"] == row["id"] and row["entries"], "Missing or displaced reference"
        )
        entries = tuple(
            dict(e, target=native.words(e["target"])) for e in row["entries"]
        )
        yield native.Ref(
            src["id"], tuple(dict.fromkeys(e["target"] for e in entries)), entries
        )
