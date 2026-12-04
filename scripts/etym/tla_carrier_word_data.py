"""Source-only 2018 TLA carrier cohorts and a two-cohort gated annotation accessor."""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
PUBLIC = ROOT / "references/evidence/tla_carrier_words"
PRIVATE = ROOT / "artifacts/tla_carrier_words"
RECEIPT = PUBLIC / "preparation.json"
SPLITS = ("dev", "test")


@dataclass(frozen=True)
class Source:
    id: str
    component: str
    member: str
    carrier: str
    text_id: str
    sentence_id: str
    address: tuple
    source: tuple
    words: tuple
    png: bytes


def roster(split):
    native.check(split in SPLITS, "Unknown split")
    seal = json.loads(RECEIPT.read_bytes())
    name = split + ".sources.jsonl.gz"
    native.check(
        native.file_hash(PUBLIC / name) == seal["files"][name], "Changed 2018 roster"
    )
    yield from native.records(PUBLIC / name)


def inputs(split):
    palette = {}
    for r in roster(split):
        keys = native.encode(r["source_text"], "source", palette)
        png = native.pack(keys, palette)
        native.check(
            keys == native.words(r["source"])
            and native.H(png) == r["png_sha256"]
            and native.read(png) == keys,
            "Native 2018 source mismatch",
        )
        yield Source(
            r["id"],
            r["component"],
            r["member"],
            r["carriers"][0],
            r["text_id"],
            r["sentence_id"],
            tuple(r["address"]),
            keys,
            tuple(r["words"]),
            png,
        )


def references(split, *, freeze_path, freeze_sha256):
    """Require both source-ordered native writer ledgers and their actual pictures."""
    native.check(split in SPLITS, "Unknown split")
    qualification = json.loads(RECEIPT.read_bytes())
    native.check(
        qualification["eligible"], "Carrier population failed prospective qualification"
    )
    p = Path(freeze_path).resolve()
    native.check(
        p == ROOT / "references/evidence/tla_dictionary_carrier_reading/freeze.json",
        "Wrong carrier release path",
    )
    native.check(
        native.file_hash(p) == freeze_sha256, "Unrecognized external freeze digest"
    )
    seal = json.loads(p.read_bytes())
    native.check(
        seal["bindings"].get(str(RECEIPT.relative_to(ROOT)))
        == native.file_hash(RECEIPT),
        "Missing data binding",
    )
    native.check(
        {"dev.emissions.jsonl.gz", "test.emissions.jsonl.gz", "pixels.zip"}
        <= seal["files"].keys(),
        "Both canonical output cohorts required",
    )
    for name, h in seal["files"].items():
        file = (p.parent / name).resolve()
        native.check(
            file.is_relative_to(p.parent) and native.file_hash(file) == h,
            "Frozen output mismatch",
        )
    for name, h in seal["bindings"].items():
        file = (ROOT / name).resolve()
        native.check(
            file.is_relative_to(ROOT) and native.file_hash(file) == h,
            "Input binding mismatch",
        )
    with ZipFile(p.parent / "pixels.zip") as images:
        for s in SPLITS:
            cases = native.records(p.parent / (s + ".emissions.jsonl.gz"))
            for r, c in zip(roster(s), cases, strict=True):
                native.check(
                    (r["id"], r["component"], r["png_sha256"])
                    == (c["id"], c["component"], c["source"]),
                    "Source order mismatch",
                )
                native.check(
                    native.H(images.read(c["source"] + ".png")) == c["source"],
                    "Source image",
                )
                for w, out in zip(r["words"], c["words"], strict=True):
                    fields = ("id", "position", "word", "start", "end", "form_sha256")
                    native.check(
                        all(w[k] == out[k] for k in fields)
                        and {
                            "known",
                            "baseline",
                            "full",
                            "exact",
                            "shuffled",
                            "baseline_record_sha256",
                        }
                        <= out.keys(),
                        "Incomplete word predictions",
                    )
                    focal = images.read(out["focal_png"] + ".png")
                    native.check(
                        native.H(focal) == out["focal_png"]
                        and native.read(focal) == (tuple(r["source"][w["word"]]),),
                        "Wrong focal picture",
                    )
    name = split + ".references.jsonl.gz"
    digest = json.loads(RECEIPT.read_bytes())["private_files"][name]
    native.check(native.file_hash(PRIVATE / name) == digest, "Changed 2018 annotations")
    with gzip.open(PRIVATE / name, "rt", encoding="utf-8") as f:
        for r, ref in zip(roster(split), map(json.loads, f), strict=True):
            native.check(
                r["id"] == ref["id"]
                and [w["id"] for w in r["words"]] == [w["id"] for w in ref["words"]],
                "Annotation order",
            )
            yield ref
