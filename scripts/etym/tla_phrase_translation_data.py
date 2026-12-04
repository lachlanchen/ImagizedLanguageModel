"""Original TLA FIT rows, component-filtered sources, and a dual-release reference join."""

import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.etym import tla_translation_data as native
from scripts.etym import tla_glossary_translation_data as upstream

ROOT = native.ROOT
PUBLIC = ROOT / "references/evidence/tla_phrase_translation_data"
RECEIPT = PUBLIC / "preparation.json"
PROTOCOL = ROOT / "references/tla_phrase_translation_data_protocol.md"
SPLITS = ("dev", "test")
train = native.train
train_palette = native.train_palette


def roster(split):
    native.check(split in SPLITS, "Unknown split")
    seal = json.loads(RECEIPT.read_bytes())
    native.check(
        native.file_hash(__file__) == seal["api_sha256"]
        and native.file_hash(PROTOCOL) == seal["protocol_sha256"],
        "Changed phrase data contract",
    )
    p = PUBLIC / (split + ".sources.jsonl.gz")
    native.check(native.file_hash(p) == seal["files"][p.name], "Changed source roster")
    return list(native.records(p))


def source_rows(split, panel=False):
    rows = roster(split)
    if panel:
        rows = sorted(
            (r for r in rows if r["panel_rank"] is not None),
            key=lambda r: r["panel_rank"],
        )
        native.check(
            [r["panel_rank"] for r in rows] == list(range(24)),
            "Incomplete phrase panel",
        )
    return rows


def _inputs(split, panel):
    rows = source_rows(split, panel)
    with ZipFile(upstream.checked(split, "sources.zip")) as archive:
        for r in rows:
            png = archive.read(r["member"])
            keys = native.words(r["source"])
            native.check(
                native.H(png) == r["png_sha256"] and native.read(png) == keys,
                "Source PNG/keys mismatch",
            )
            yield native.Source(
                r["id"],
                keys,
                png,
                r["component"],
                r["corpus"],
                r["row"],
                r["source_text"],
            )


def inputs(split):
    yield from _inputs(split, False)


def panel_inputs(split):
    yield from _inputs(split, True)


def authenticate(freeze_path, freeze_sha256, relay_path, relay_sha256):
    """Validate both full native cohorts and all 48 matched relay responses before labels."""
    native_path = Path(freeze_path).resolve()
    for path, pin, is_relay in (
        (native_path, freeze_sha256, False),
        (Path(relay_path).resolve(), relay_sha256, True),
    ):
        native.check(native.file_hash(path) == pin, "Wrong external release digest")
        seal = json.loads(path.read_bytes())
        native.check(
            seal["bindings"].get(str(RECEIPT.relative_to(ROOT)))
            == native.file_hash(RECEIPT),
            "Unbound phrase sources",
        )
        if is_relay:
            native.check(
                seal["bindings"].get(str(native_path.relative_to(ROOT)))
                == freeze_sha256,
                "Wrong native release in relay",
            )
        native.check(
            upstream.REQUIRED <= seal["files"].keys(), "Missing joint output files"
        )
        for name, h in seal["files"].items():
            p = path.parent / name
            native.check(
                p.resolve().is_relative_to(path.parent) and native.file_hash(p) == h,
                "Changed output " + name,
            )
        for s in SPLITS:
            prefix = "" if s == "dev" else "test_"
            cases = json.loads(
                (path.parent / (prefix + "emissions.json")).read_bytes()
            )["cases"]
            order = [
                (r["id"], r["component"], r["png_sha256"])
                for r in source_rows(s, panel=is_relay)
            ]
            native.check(
                order
                == [
                    (r["id"], r["component"], r["source_png" if is_relay else "source"])
                    for r in cases
                ],
                "Incomplete or reordered cohort",
            )
            with ZipFile(path.parent / (prefix + "pixels.zip")) as images:
                for r in cases:
                    names = (
                        {"relay"}
                        if is_relay
                        else {"context", "ink", "nearest", "exchanged"}
                    )
                    native.check(names == r["arms"].keys(), "Incomplete arm set")
                    for arm in r["arms"].values():
                        h = arm["png"]
                        native.check(
                            native.H(images.read(h + ".png")) == h,
                            "Incorrect output PNG",
                        )


def references(split, *, freeze_path, freeze_sha256, relay_path, relay_sha256):
    authenticate(freeze_path, freeze_sha256, relay_path, relay_sha256)
    wanted = [r["id"] for r in roster(split)]
    ids = set(wanted)
    sources = native.records(upstream.checked(split, "sources.jsonl.gz"))
    with gzip.open(
        upstream.checked(split, "references.jsonl.gz", private=True), "rb"
    ) as f:
        matched = 0
        for r, line in zip(sources, f, strict=True):
            if r["id"] in ids:
                a = json.loads(line)
                native.check(
                    a["id"] == wanted[matched] == r["id"] and a["entries"],
                    "Invalid attached alternative",
                )
                entries = tuple(
                    dict(e, target=native.words(e["target"])) for e in a["entries"]
                )
                yield native.Ref(
                    a["id"], tuple(dict.fromkeys(e["target"] for e in entries)), entries
                )
                matched += 1
        native.check(matched == len(wanted), "Missing phrase sources")
