"""Compare early and late positions within the same already-scored passages."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_held_position_table import ROOT, check_pin, digest, read


def paired_segments(tokens, record_starts, differences, line_end, window, mode):
    """Both complete bins must share a passage, a source record and an attention window."""
    n = len(tokens)
    if len(differences) != n - 1:
        raise ValueError("Expected one saved loss difference per next-token event")
    boundaries = (
        np.flatnonzero(tokens == line_end) + 1 if mode == "newline" else record_starts
    )
    boundaries = np.unique(boundaries[(boundaries > 0) & (boundaries < n)])
    pairs = []
    for start, end in zip(boundaries, np.r_[boundaries[1:], n], strict=True):
        last = start + 255
        if last >= end or start < ((last - 1) // window) * window:
            continue
        record = np.searchsorted(record_starts, start, side="right") - 1
        if record != np.searchsorted(record_starts, last, side="right") - 1:
            continue
        # differences[i-1] is the score gap for target token i.
        early = differences[start + 3 : start + 7].mean()
        late = differences[start + 127 : start + 255].mean()
        pairs.append(
            (int(start), int(record_starts[record]), float(early), float(late))
        )
    return pairs


def compare(pairs):
    if not pairs:
        return dict(passages=0, records=0)
    start, doc, early, late = np.asarray(pairs).T
    change = late - early
    docs, groups = np.unique(doc, return_inverse=True)
    sums = np.bincount(groups, weights=change)
    sizes = np.bincount(groups)
    rng = np.random.default_rng(20261204)
    indices = rng.integers(len(docs), size=(10000, len(docs)))
    boot = sums[indices].sum(1) / sizes[indices].sum(1)
    return dict(
        passages=len(start),
        records=len(docs),
        early_gap=float(early.mean()),
        late_gap=float(late.mean()),
        paired_change=float(change.mean()),
        cluster_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        increases=int((change > 0).sum()),
        cases=pairs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("recount", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table, receipt = read(args.table), read(args.recount)
    check_pin(args.table, receipt["table_sha256"])
    data = ROOT / table["data"]
    net_path, learner_path = ROOT / table["network"], ROOT / table["learner"]
    for path, field in [
        (net_path, "network"),
        (learner_path, "learner"),
        (data / "roster.jsonl", "roster"),
    ]:
        check_pin(path, receipt[field + "_sha256"])
    pin = read(ROOT / "references/evidence/e79_station/setting_b_data.json")[
        "files_sha256"
    ]
    doc = np.array(
        [
            json.loads(line)["first_token"]
            for line in (data / "roster.jsonl").read_bytes().splitlines()
        ]
    )
    results = {}
    base = 0
    with np.load(net_path) as net, np.load(learner_path) as learner:
        for split in ("dev", "test"):
            path = data / (split + "_tokens.npy")
            check_pin(path, pin[path.name])
            tokens = np.load(path)
            gap = learner[split + "_frozen"][1:].astype(np.float64) + np.log2(
                np.maximum(net[split].astype(np.float64), 1e-12)
            )
            results[split] = {
                mode: compare(
                    paired_segments(
                        tokens, doc - base, gap, table["line_end"], table["seq"], mode
                    )
                )
                for mode in ("newline", "record")
            }
            base += len(tokens)
    args.out.write_text(
        json.dumps(
            dict(
                table_sha256=digest(args.table),
                recount_sha256=digest(args.recount),
                parts=results,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
