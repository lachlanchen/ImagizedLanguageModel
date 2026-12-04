"""Reconcile the two admitted visual lexicons and replay sealed, source-only CLI requests."""

import argparse
import base64
from collections import Counter, defaultdict
import gzip
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.etym import tla_dictionary_spelling as old
from scripts.etym import tla_lemma_spellings_2025 as recent
from scripts.etym import tla_open_form_data as sources
from scripts.etym import tla_translation_data as native
from scripts.etym import tla_word_reading_data as fit

ROOT = native.ROOT
EVIDENCE = ROOT / "references/evidence"
OUT = EVIDENCE / "tla_dictionary_reader_audit"
MODEL = ROOT / "models/tla_dictionary_reader"
FREEZE = EVIDENCE / "tla_dictionary_reading"
INDEX_PIN = "910d57af42db92c19325a638a5b50c2fb01627687fd149a91cdd39bf93921b51"
PINS = {
    old.RECEIPT: "ecdc51396a5a6af38d054b41d085f8320a7bad1bb16dbb77d8d71aac065edfed",
    recent.RECEIPT: recent.RECEIPT_SHA256,
    fit.RECEIPT: old.FIT_RECEIPT,
    MODEL / "fit.json": INDEX_PIN,
}
EDITIONS = ("TLA2018", "TLA2025")


def verify(path, sha):
    if native.file_hash(path) != sha:
        raise ValueError(f"Changed file {path}")


def verified_receipt(path, sha):
    verify(path, sha)
    receipt = json.loads(path.read_bytes())
    for name, value in receipt["bindings"].items():
        verify(ROOT / name, value)
    for name, value in receipt["files"].items():
        verify(path.parent / name, value)
    return receipt


def compare_groups(left, right):
    """Partition shared keys by the equality and intersection of their value sets."""
    counts = Counter()
    for key in left.keys() & right.keys():
        a, b = left[key], right[key]
        if a == b:
            label = "equal_singleton" if len(a) == 1 else "equal_multiple"
        elif a < b:
            label = "2018_proper_subset"
        elif b < a:
            label = "2025_proper_subset"
        elif a & b:
            label = "partial_overlap"
        else:
            label = "disjoint"
        counts[label] += 1
    return dict(sorted(counts.items()))


def partition(first, second):
    return {
        "2018_only": len(first - second),
        "both": len(first & second),
        "2025_only": len(second - first),
        "union": len(first | second),
    }


def entry_metadata(edition, row):
    if edition == "TLA2018":
        wording = [
            t["value"]
            for t in row["translations"]
            if t.get("lang") == "de" and t.get("value")
        ]
        metadata = {
            k: row[k]
            for k in ("word_index", "word_id", "raw_codes", "order_kind", "name")
        }
        metadata.update(spelling=row["unicode"], german=wording)
    else:
        metadata = dict(
            name=row["raw"]["transliterationLUT"],
            wikidata_id=row["wikidata_id"],
            spelling=row["hieroglyphs"],
            german=[row["german"]] if row["german"] else [],
        )
    return dict(edition=edition, row=row["row"], lemma_id=row["lemma_id"], **metadata)


def inventory():
    for path, digest in PINS.items():
        verify(path, digest)
    receipt = verified_receipt(MODEL / "fit.json", INDEX_PIN)
    with gzip.open(MODEL / "dictionary.json.gz", "rb") as stream:
        actual = json.load(stream)
    by_form = [defaultdict(set), defaultdict(set)]
    by_id = [defaultdict(set), defaultdict(set)]
    addresses = set()
    next_index = 0
    for side, rows in enumerate((old.entries(), recent.spellings())):
        edition = EDITIONS[side]
        for row in rows:
            keys = tuple(row["keys"])
            lemma = row["lemma_id"]
            address = (edition, row["row"])
            item = actual[next_index]
            expected = entry_metadata(edition, row)
            if (
                address in addresses
                or tuple(item["keys"]) != keys
                or item["entry"] != expected
                or native.H(native.dump(keys)) != row["form_sha256"]
            ):
                raise ValueError(f"Dictionary address mismatch {address}")
            by_form[side][keys].add(lemma)
            by_id[side][lemma].add(keys)
            addresses.add(address)
            next_index += 1
    if next_index != len(actual) or next_index != receipt["entries"]:
        raise ValueError("Index includes extra or missing addresses")

    tiles = {k for words in by_form for word in words for k in word}
    palettes = (old.palette(), recent.palette())
    with gzip.open(MODEL / "tiles.bin.gz", "rb") as stream:
        for k in sorted(tiles):
            raw = stream.read(1024)
            if native.H(raw) != k or any(
                bank[k] != raw for bank in palettes if k in bank
            ):
                raise ValueError(f"Dictionary tile mismatch {k}")
        if stream.read(1):
            raise ValueError("Extra tile data")

    train_path = fit.checked("fit.jsonl.gz")
    verify(train_path, old.FIT_SHA)
    trained = Counter()
    for line in fit.records(train_path):
        for word, label in zip(line["words"], line["labels"], strict=True):
            if word["id"] != label["id"]:
                raise ValueError("Training occurrence mismatch")
            trained[label["lemma_id"]] += 1
    if len(trained) != 6265 or trained.total() != 64522:
        raise ValueError("Training lemma inventory changed")
    left, right = (set(d) for d in by_id)
    pairs = [
        {(word, lemma) for word, ids in group.items() for lemma in ids}
        for group in by_form
    ]
    all_forms = by_form[0].keys() | by_form[1].keys()
    union_ambiguity = Counter(
        len(by_form[0].get(w, set()) | by_form[1].get(w, set())) for w in all_forms
    )
    checks = (
        len(left | right),
        len(all_forms),
        len(tiles),
        sum(n for k, n in union_ambiguity.items() if k > 1),
    )
    if checks != tuple(
        receipt[k] for k in ("lemmas", "forms", "tiles", "ambiguous_forms")
    ):
        raise ValueError("Index summary mismatch")
    # Neither edition's ID set contains the other's. Preserve the original
    # record addresses so these cases can be inspected without recomputing.
    conflicts = {
        w: []
        for w in by_form[0].keys() & by_form[1].keys()
        if by_form[0][w] - by_form[1][w] and by_form[1][w] - by_form[0][w]
    }
    for item in actual:
        keys = tuple(item["keys"])
        if keys in conflicts:
            conflicts[keys].append(
                {
                    k: item["entry"][k]
                    for k in ("edition", "row", "lemma_id", "spelling")
                }
            )
    return {
        "bindings": {
            str(p.relative_to(ROOT)): v
            for p, v in {**PINS, train_path: old.FIT_SHA}.items()
        },
        "index_assets_sha256": receipt["files"],
        "verified_addresses": dict(Counter(e for e, _ in addresses)),
        "native_tiles_verified": len(tiles),
        "forms": partition(set(by_form[0]), set(by_form[1])),
        "lemma_ids": partition(left, right),
        "exact_form_id_pairs": partition(*pairs),
        "shared_forms_by_lemma_sets": compare_groups(*by_form),
        "shared_forms_with_ids_unique_to_each_edition": {
            native.H(native.dump(w)): rows for w, rows in conflicts.items()
        },
        "shared_lemmas_by_form_sets": compare_groups(*by_id),
        "combined_forms_by_number_of_distinct_ids": dict(
            sorted(union_ambiguity.items())
        ),
        "fit_occurrences": trained.total(),
        "fit_distinct_ids": len(trained),
        "dictionary_ids_outside_fit": partition(
            left - trained.keys(), right - trained.keys()
        ),
        "dictionary_ids_in_fit": partition(
            left & trained.keys(), right & trained.keys()
        ),
        "fit_ids_in_neither_dictionary": len(trained.keys() - (left | right)),
    }


class Pictures(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            attrs = dict(attrs)
            prefix, encoded = attrs["src"].split(",", 1)
            if prefix != "data:image/png;base64":
                raise ValueError("Non-native image in inspection page")
            self.items.append((attrs["alt"], base64.b64decode(encoded, validate=True)))


def replay(sha):
    receipt = verified_receipt(FREEZE / "freeze.json", sha)
    if receipt["bindings"].get("models/tla_dictionary_reader/fit.json") != INDEX_PIN:
        raise ValueError("Freeze does not bind the terminal reader")
    verified_receipt(MODEL / "fit.json", INDEX_PIN)
    with gzip.open(MODEL / "dictionary.json.gz", "rb") as stream:
        grouped = defaultdict(list)
        for row in json.load(stream):
            grouped[tuple(row["keys"])].append(row["entry"])
    forms = sorted(grouped)
    cases = []
    with TemporaryDirectory() as tmp, ZipFile(FREEZE / "pixels.zip") as pixels:
        stage = Path(tmp)
        for split in ("dev", "test"):
            src = next(sources.inputs(split))
            case = next(native.records(FREEZE / (split + ".emissions.jsonl.gz")))
            if (case["id"], case["component"], case["source"]) != (
                src.id,
                src.component,
                src.png_sha256,
            ) or pixels.read(case["source"] + ".png") != src.png:
                raise ValueError("First source differs")
            paths = [stage / (split + ext) for ext in (".png", ".json", ".html")]
            source, output, html = paths
            source.write_bytes(src.png)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.read_tla_dictionary",
                    "--source",
                    str(source),
                    "--output",
                    str(output),
                    "--html",
                    str(html),
                ],
                cwd=ROOT,
                check=True,
                timeout=120,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
            )
            result = json.loads(output.read_bytes())
            if result["source_sha256"] != src.png_sha256:
                raise ValueError("CLI source digest differs")
            pictures = Pictures()
            pictures.feed(html.read_text(encoding="utf-8"))
            shown = iter(pictures.items)
            if next(shown) != ("Complete pictured Egyptian source", src.png):
                raise ValueError("HTML source differs")
            witness_count = 0
            for actual, frozen, loc in zip(
                result["words"], case["words"], src.words, strict=True
            ):
                baseline = actual.pop("baseline_record")
                entries = actual.pop("dictionary_entries")
                indices = actual["witness_indices"]
                if entries != [grouped[forms[i]] for i in indices]:
                    raise ValueError("CLI dictionary addresses differ")
                comparable = dict(
                    actual,
                    baseline_record_sha256=native.H(native.dump(baseline)),
                    id=loc.id,
                    focal_png=native.H(loc.png),
                )
                if comparable != frozen:
                    raise ValueError(f"CLI decision differs on {loc.id}")
                if next(shown) != (
                    "Pictured word",
                    pixels.read(frozen["focal_png"] + ".png"),
                ):
                    raise ValueError("HTML word crop differs")
                for index in indices:
                    alt, png = next(shown)
                    if alt != "Dictionary spelling" or native.read(png) != (
                        forms[index],
                    ):
                        raise ValueError("HTML dictionary witness differs")
                witness_count += sum(map(len, entries))
            if next(shown, None) is not None:
                raise ValueError("Extra HTML image")
            cases.append(
                dict(
                    split=split,
                    id=src.id,
                    component=src.component,
                    words=len(src.words),
                    witness_addresses=witness_count,
                    html_images=len(pictures.items),
                    source_sha256=src.png_sha256,
                    json_sha256=native.file_hash(output),
                    html_sha256=native.file_hash(html),
                )
            )
        OUT.mkdir(exist_ok=True)
        for path in stage.iterdir():
            if path.suffix in (".html", ".json"):
                (OUT / path.name).write_bytes(path.read_bytes())
    return {
        "freeze_sha256": sha,
        "fit_sha256": INDEX_PIN,
        "verified_bindings": len(receipt["bindings"]),
        "verified_files": receipt["files"],
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", metavar="JOINT_FREEZE_SHA256")
    args = parser.parse_args()
    report = replay(args.replay) if args.replay else inventory()
    name = "cli_replay.json" if args.replay else "edition_overlap.json"
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(name, native.file_hash(OUT / name))
