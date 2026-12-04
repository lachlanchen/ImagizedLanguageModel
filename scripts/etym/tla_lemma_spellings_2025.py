"""Read the academies' 2025 TLA lemma spellings, or rebuild them from the deposit."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "references/evidence/tla_lemma_spellings_2025"
RECEIPT = PUBLIC / "preparation.json"
SOURCE = ROOT / "artifacts/tla_lexical_supervision"
CSV = "TLA-lemmata-Wikidata-2024.csv"
CARD = "TLA-lemmata-Wikidata-2024-README.md"
ORIGINALS = {
    CSV: "841bee82e1e3899caf529299216c0c5741f8b604654bc37d3c841beeaa14f23f",
    CARD: "2082e90130e647c3d23d62509459ee6a046bf38dcb7795ddc5120e7018edd26e",
}
RECEIPT_SHA256 = "edb2d389312f18bbc314dd80c4d14f862ef4e006645f52605ba9c46f07951a9c"


def checked(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return content


def payload(name):
    receipt = json.loads(checked(RECEIPT, RECEIPT_SHA256))
    return gzip.decompress(checked(PUBLIC / name, receipt["files"][name]["sha256"]))


def records():
    """All CSV records in original order, including blank and non-renderable spellings."""
    for line in io.BytesIO(payload("records.jsonl.gz")):
        yield json.loads(line)


def spellings():
    """One row for every exactly renderable lemma. Shared spellings retain every ID."""
    return (row for row in records() if row["status"] == "strict")


def palette():
    """Native sign tile SHA-256 to 1,024 row-major uint8 ink bytes (white is zero)."""
    data = payload("tiles.bin.gz")
    if len(data) % 1024:
        raise ValueError("Incomplete sign tile")
    chips = (data[i : i + 1024] for i in range(0, len(data), 1024))
    return {sha256(chip).hexdigest(): chip for chip in chips}


def project(raw, row, bank):
    from scripts.etym import tla_translation_data as native

    signs = raw["hieroglyphs"]
    codepoints = list(map(ord, signs))
    tags = re.findall(r"<g>([^<>]*)</g>", signs)
    keys = digest = None
    if not signs:
        status = "empty"
    elif "<" in signs or ">" in signs:
        status = "markup"
    elif any(0x13430 <= cp <= 0x1345F for cp in codepoints):
        status = "layout"
    elif not all(0x13000 <= cp <= 0x1342F for cp in codepoints):
        status = "non_sign"
    else:
        words = native.encode(signs, "source", bank)
        if len(words) != 1 or native.read(native.pack(words, bank)) != words:
            raise ValueError(f"Sign strip did not round-trip on row {row}")
        keys = list(words[0])
        digest = native.H(native.dump(keys))
        status = "strict"
    return dict(
        row=row,
        lemma_id=raw["tlaID"],
        wikidata_id=raw["wikidataID"],
        hieroglyphs=signs,
        codepoints=codepoints,
        jsesh_tags=tags,
        keys=keys,
        form_sha256=digest,
        status=status,
        german=raw["senses"]
        if raw["sensesLanguage"] == "DE" and raw["senses"]
        else None,
        raw=raw,
    )


def prepare(source, dest):
    from scripts.etym import tla_translation_data as native

    originals = {name: checked(source / name, pin) for name, pin in ORIGINALS.items()}
    reader = csv.DictReader(io.StringIO(originals[CSV].decode("utf-8-sig"), newline=""))
    bank = {}
    rows = [project(raw, i, bank) for i, raw in enumerate(reader, 1)]
    by_surface = defaultdict(set)
    by_lemma = defaultdict(set)
    for row in rows:
        if row["keys"] is not None:
            by_surface[row["form_sha256"]].add(row["lemma_id"])
            by_lemma[row["lemma_id"]].add(row["form_sha256"])
    strict = [r for r in rows if r["status"] == "strict"]
    homographs = [ids for ids in by_surface.values() if len(ids) > 1]
    counts = dict(
        rows=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        unique_lemma_ids=len({r["lemma_id"] for r in rows}),
        unique_wikidata_ids=len({r["wikidata_id"] for r in rows}),
        unique_raw_records=len({tuple(r["raw"].values()) for r in rows}),
        senses_language=dict(Counter(r["raw"]["sensesLanguage"] for r in rows)),
        german_records=sum(r["german"] is not None for r in rows),
        strict_german_records=sum(r["german"] is not None for r in strict),
        strict_forms=len(by_surface),
        strict_lemma_ids=len(by_lemma),
        strict_raw_strings=len({r["hieroglyphs"] for r in strict}),
        strict_ids_with_multiple_forms=sum(
            len(forms) > 1 for forms in by_lemma.values()
        ),
        strict_forms_with_multiple_ids=len(homographs),
        strict_form_id_pairs_on_shared_forms=sum(map(len, homographs)),
        max_ids_per_strict_form=max(map(len, by_surface.values())),
        native_tiles=len(bank),
        strict_sign_cells=sum(len(r["keys"]) for r in strict),
    )
    ledger = b"".join(native.dump(row) + b"\n" for row in rows)
    tiles = b"".join(bank[key] for key in sorted(bank))
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, content in (("records.jsonl.gz", ledger), ("tiles.bin.gz", tiles)):
        path = dest / name
        with path.open("wb") as stream, gzip.GzipFile(
            filename="", mode="wb", fileobj=stream, mtime=0
        ) as gz:
            gz.write(content)
        files[name] = dict(sha256=native.file_hash(path), bytes=path.stat().st_size)
    receipt = dict(
        title="Thesaurus Linguae Aegyptiae Lemmata in Wikidata 2024",
        publication_date="2025-12-19",
        corpus_version=19,
        editors=[
            "Tonio Sebastian Richter",
            "Daniel A. Werning",
            "Hans-Werner Fischer-Elfert",
            "Peter Dils",
        ],
        institutions=[
            "Berlin-Brandenburg Academy of Sciences and Humanities",
            "Saxon Academy of Sciences and Humanities in Leipzig",
        ],
        original_wikidata_contributor="ThesaurusLinguaeAegyptiaeBot",
        deposit="https://nbn-resolving.org/urn:nbn:de:kobv:b4-opus4-54021",
        license="CC BY-SA 4.0",
        license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        originals={
            name: dict(
                url="https://edoc.bbaw.de/files/5402/" + name,
                sha256=ORIGINALS[name],
                bytes=len(content),
            )
            for name, content in originals.items()
        },
        row_address="One-based CSV data record after the header. raw preserves all fourteen fields.",
        strict_rule="Nonempty sequence of U+13000 through U+1342F, one visible 32px sign tile per scalar, with full PNG round-trip.",
        form_hash="SHA-256 of compact UTF-8 JSON list of lowercase tile SHA-256 strings in order.",
        raw_fields=reader.fieldnames,
        counts=counts,
        files=files,
        codec_sha256=native.file_hash(native.__file__),
        source_font=native.FONTS["source"].name,
        source_font_sha256=native.file_hash(native.FONTS["source"]),
    )
    (dest / RECEIPT.name).write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=PUBLIC)
    args = parser.parse_args()
    prepare(args.source, args.output)
