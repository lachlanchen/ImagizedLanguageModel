"""Reconstruct every ordered pair of gallery addresses in the training schedule."""
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/seal_gloss_reader"
OUT = ROOT / "references/evidence/seal_gloss_fit"


def verify():
    release = json.loads((MODEL / "fit.json").read_text())
    for path, pin in release["bindings"].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == pin
    for name, pin in release["files"].items():
        assert hashlib.sha256((MODEL/name).read_bytes()).hexdigest() == pin
    raw = (OUT/"steps.jsonl.gz").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == release["rows_sha256"]
    logs = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    with gzip.open(MODEL/"dictionary.json.gz", "rt") as f:
        rows = json.load(f)["rows"]
    excluded = set(release["excluded_training_atlas"])
    books, atlas = {}, defaultdict(list)
    for i, item in enumerate(rows):
        if not item["closed"] or item["ref"] in excluded:
            continue
        head = item["head"]
        if item["ref"].startswith("evobc:"):
            atlas[head].append(i)
        else:
            assert head not in books
            books[head] = i
    heads = sorted(books)
    rng = np.random.default_rng(20261204)
    seen, pairs = set(), set()
    other_source = 0
    for step, record in enumerate(logs, 1):
        left, right = [], []
        for idx in rng.choice(len(heads), size=min(96,len(heads)), replace=False):
            h = heads[idx]
            bank = atlas[h] or [books[h]]
            witness = bank[int(rng.integers(len(bank)))]
            left.append(books[h])
            right.append(witness)
            seen.add(h)
            pairs.add((books[h], witness))
            other_source += int(witness != books[h])
        assert record["step"] == step and math.isfinite(record["loss"])
        assert hashlib.sha256(np.array(left + right, dtype="<i4").tobytes()).hexdigest() == record["indices_sha256"]
    assert len(logs) == 1200 and seen == set(heads)
    return dict(fit_sha256=hashlib.sha256((MODEL/"fit.json").read_bytes()).hexdigest(),
                updates_verified=len(logs), enrolled_heads=len(heads), exposed_heads=len(seen),
                pair_presentations=len(logs)*min(96,len(heads)), unique_pairs=len(pairs),
                different_source_pairs=other_source, index_sha256=release["rows_sha256"],
                scope="Ordered pair schedule and terminal assets. No optimizer rerun.")


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
