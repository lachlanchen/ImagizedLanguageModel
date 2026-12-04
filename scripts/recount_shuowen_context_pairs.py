"""Recompute pair scores scalar-by-scalar from saved integer counts and physical target addresses."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scripts.reserve_shuowen_context import OUT, entries
from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_visual_derivative_assessment import file_sha


def recount(native_pin, numeric_pin):
    native = OUT.with_name("shuowen_context_reading")
    require(
        file_sha(native / "freeze.json") == native_pin
        and file_sha(OUT / "numerical.json") == numeric_pin,
        "Detached release",
    )
    result = read(OUT / "numerical.json")
    for f, pin in result["files"].items():
        require(file_sha(OUT / f) == pin, f)
    fit = Path("models/shuowen_context_reader")
    require(
        file_sha(fit / "fit.json")
        == read(native / "freeze.json")["bindings"][str(fit / "fit.json")],
        "Model receipt",
    )
    counts = fit / "counts.json.gz"
    require(
        file_sha(counts) == read(fit / "fit.json")["files"][counts.name],
        "Changed counts",
    )
    with gzip.open(counts) as stream:
        c = json.load(stream)
    lens = dict(c["lengths"])
    radicals = sorted(c["radicals"])
    global_counts = [Counter() for _ in range(4)]
    totals = {}
    for radical, buckets in c["radicals"].items():
        for j, b in enumerate(buckets):
            global_counts[j].update(b)
            totals[radical, j] = sum(b.values())
    grand = [sum(b.values()) for b in global_counts]
    sources = {
        r["id"]: r
        for s in ("dev", "test")
        for r in entries(native / (s + ".emissions.jsonl.gz"))
    }
    targets = {r["id"]: r["body_keys"] for r in entries(OUT / "exact.jsonl.gz")}

    @lru_cache(maxsize=8192)
    def score(sid, mode, body):
        st = sources[sid]["arms"][mode]["state"]
        q = st["q"]
        n = len(body)
        bits = -math.log2((lens.get(n, 0) + 2.0 ** (-n)) / (sum(lens.values()) + 1))
        cells = st["context_keys"]
        features = []
        if cells:
            mask = cells.index(None)
            for idx, key in enumerate(cells):
                if key is not None:
                    features.append(key)
                    if mode != "bag":
                        features.append(str(max(-4, min(4, idx - mask))) + "/" + key)
        for i, key in enumerate(body):
            j = min(i, 3)
            global_mass = global_counts[j][key] / grand[j]
            base = global_mass
            if q is not None:
                base = math.fsum(
                    v
                    * (c["radicals"][r][j].get(key, 0) + 8 * global_mass)
                    / (totals[r, j] + 8)
                    for r, v in zip(radicals, q, strict=True)
                    if v
                )
            mass = base
            if features:
                summands = []
                for f in features:
                    b = c["features"].get(f)
                    bucket = {} if b is None else b[j]
                    summands.append(
                        (bucket.get(key, 0) + 4 * base) / (sum(bucket.values()) + 4)
                    )
                mass = math.fsum(summands) / len(features)
            bits += 8202 if mass == 0 else -math.log2(mass * (1023 / 1024))
        return bits

    per_split = {}
    max_error = 0.0
    checked = 0
    for split in ("dev", "test"):
        primary = []
        rows = [r for r in entries(OUT / "pairs.jsonl.gz") if r["split"] == split]
        for row in rows:
            actual = {}
            for mode in ("ordered", "image", "exchanged", "bag", "context"):
                costs = [
                    score(s, mode, tuple(targets[t]))
                    if None not in targets[t]
                    else None
                    for s in row["ids"]
                    for t in row["ids"]
                ]
                for value, stored in zip(costs, row["costs"][mode], strict=True):
                    if value is None:
                        require(stored is None, "Missing target")
                    else:
                        max_error = max(max_error, abs(value - stored))
                        checked += 1
                delta = (
                    0
                    if None in costs
                    else math.fsum([costs[1], costs[2], -costs[0], -costs[3]])
                )
                actual[mode] = 0.5 if abs(delta) <= 1e-10 else int(delta > 0)
                require(
                    actual[mode] == row["decisions"][mode],
                    "Different independent decision",
                )
            if row["kind"] == "primary":
                primary.append(actual)
        per_split[split] = {}
        for mode in ("image", "exchanged"):
            diffs = np.array([r["ordered"] - r[mode] for r in primary])
            rng = np.random.default_rng(20261221)
            draws = [
                rng.choice(diffs, len(diffs), replace=True).mean() for _ in range(10000)
            ]
            interval = np.quantile(draws, [0.025, 0.975]).tolist()
            require(
                interval
                == result["splits"][split]["primary"]["ordered_minus"][mode][
                    "interval"
                ],
                "Different bootstrap",
            )
            per_split[split][mode] = interval
    require(max_error < 1e-10, "Likelihood differs beyond decision tolerance")
    save(
        OUT / "recount.json",
        encode(
            dict(
                native=native_pin,
                numerical=numeric_pin,
                matrices_verified=checked // 4,
                individual_costs_verified=checked,
                maximum_absolute_error_bits=max_error,
                intervals=per_split,
            )
        ),
    )
    print(file_sha(OUT / "recount.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native")
    parser.add_argument("numerical")
    args = parser.parse_args()
    recount(args.native, args.numerical)
