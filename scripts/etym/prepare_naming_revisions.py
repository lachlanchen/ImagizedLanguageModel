"""Select authentic, source-linked Wikipedia training revisions about a name."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.fit_visual_clause_split import digest, unavailable
from scripts.natural_reason_data import ROOT

DATA = ROOT / "data/wiki_split_source"
OUT = ROOT / "datasets/ilm_etym/origin_revisions"
PROTOCOL = ROOT / "references/origin_revision_training_data_protocol.md"
SOURCES = ROOT / "references/evidence/visual_boundary_origins/sources.json"
DICTIONARY = ROOT / "artifacts/visual_boundary_origins/inputs.json"
CUES = ("named after", "named for", "named in honor of", "named in honour of", "takes its name from",
        "took its name from", "derives its name from", "derived its name from", "gets its name from",
        "got its name from", "the name refers to")
MATCH = re.compile(r"\b(" + "|".join(CUES) + r")\b", re.I)
TRAIN_HASH = "42234243209fbb8f11405372284d634728faf47eafd5799cefb932c06c7b3a54"
TUNE_HASH = "67118f483438fc9f0ba12e63dc37f0eeff8bbad1873157509ced7e3e46582312"
VALID_HASH = "63931ff45b7d95d60480bdcd466d69894fc02a0ec975cab8d0955e9b8cceb922"


def normalize(s):
    return " ".join(s.casefold().split())


def sh(s):
    return sha256(s.encode()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = OUT / "roster.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    training = DATA / "train.tsv.zip"
    pins = {training: TRAIN_HASH, DATA / "tune.tsv": TUNE_HASH, DATA / "validation.tsv": VALID_HASH,
            DICTIONARY: json.loads(SOURCES.read_text())["files"]["inputs.json"]}
    for path, expected in pins.items():
        if digest(path) != expected:
            raise ValueError(f"Unexpected source bytes at {path}")
    excluded = {normalize(r["source"]) for r in json.loads(DICTIONARY.read_text())}
    for path in (DATA / "tune.tsv", DATA / "validation.tsv"):
        with path.open("rb") as f:
            for line in f:
                excluded.add(normalize(line.split(b"\t", 1)[0].decode()))
    records = {}
    counts = Counter()
    cue_counts = Counter()
    with ZipFile(training) as z, z.open("train.tsv") as lines:
        for n, line in enumerate(lines, 1):
            counts["training_rows_examined"] += 1
            src, dst = line.rstrip(b"\r\n").split(b"\t", 1)
            src = src.decode()
            key = normalize(src)
            match = MATCH.search(key)
            if not match:
                counts["no_cue"] += 1
                continue
            target = [s.strip() for s in dst.decode().split("<::::>")]
            sizes = [len(s.split()) for s in target]
            if not (10 <= len(src.split()) <= 100 and len(sizes) == 2 and min(sizes) >= 3
                    and max(sizes) <= 100 and sum(sizes) <= 140):
                counts["shape_excluded"] += 1
            elif key in excluded:
                counts["held_overlap"] += 1
            elif key in records:
                counts["duplicate_source"] += 1
            elif any(unavailable(c) for s in [src, *target] for c in set(s) if not c.isspace()):
                counts["unrenderable"] += 1
            else:
                cue = match.group()
                cue_counts[cue] += 1
                records[key] = dict(release_row=n, source=src, target=target, cue=cue,
                                    order=sh("origin-revision-training-1|" + key),
                                    source_family=sh(key), row_sha256=sha256(line.rstrip(b"\r\n")).hexdigest(),
                                    target_sha256=sh("\n".join(target)))
    rows = sorted(records.values(), key=lambda r: r["order"])
    assert sum(v for k, v in counts.items() if k != "training_rows_examined") + len(rows) == counts["training_rows_examined"]
    with TemporaryDirectory(dir=OUT) as tmp:
        staging = Path(tmp)
        name = "en_wikisplit.jsonl.gz"
        with gzip.GzipFile(filename=str(staging / name), mode="wb", mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        decision = dict(source_release="WikiSplit train.tsv, row numbers begin at 1", license="CC BY-SA 4.0",
                        sha256=digest(staging/name), rows=len(rows), counts=dict(counts), cues=dict(cue_counts),
                        protocol=digest(PROTOCOL), training_sha256=TRAIN_HASH,
                        excluded_source_columns={"tune": TUNE_HASH, "validation": VALID_HASH},
                        excluded_dictionary_receipt=digest(SOURCES), review=[r["order"] for r in rows[:24]])
        (staging/"roster.json").write_text(json.dumps(decision, indent=2) + "\n")
        (staging/name).replace(OUT/name)
        (staging/"roster.json").replace(receipt)
    print(json.dumps(decision["counts"]), len(rows))


if __name__ == "__main__":
    main()
