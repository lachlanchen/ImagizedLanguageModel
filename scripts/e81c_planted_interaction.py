#!/usr/bin/env python3
"""E81c (references/interactions_finer_grain_calibration_protocol.md): how small an interaction could
E81's estimator have seen?

At a share eps of positions the kind of the next sign is replaced by g(kind 32 back, kind 48 back) for one
fixed random map g, which plants an interaction of known size spread evenly over all pairs of kinds. E81's
estimator is then run on the planted text and its report set beside the planted size.

    python3 scripts/e81c_planted_interaction.py run     # every grain and share, saved as it finishes
    python3 scripts/e81c_planted_interaction.py         # assemble calibration.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e81_interactions_finer_grain as e81  # noqa: E402
from measure_interactions_by_distance import KAPPAS, fit_sum, loss  # noqa: E402

EVID = e81.EVID
I, J = 32, 48
SHARES = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
GRAINS = {"T64": e81.GRAINS["T64"], "T256": e81.GRAINS["T256"]}


def plant(stream, K, eps):
    """The stream of next signs with the share eps of positions replaced by g(sign I back, sign J back)."""
    rng = np.random.default_rng(1)
    g = np.random.default_rng(2).integers(0, K, (K, K)).astype(np.uint16)
    y = stream.copy()
    for a in range(0, e81.TOTAL, e81.CHUNK):
        b = min(a + e81.CHUNK, e81.TOTAL)
        t = a + np.flatnonzero(rng.random(b - a) < eps)
        t = t[t >= J]
        y[t] = g[stream[t - I], stream[t - J]]
    return y, g


def sum_of(streams, K):
    N = e81.table(streams, *e81.PARTS[0], (I, J), K) + 0.01
    P, _ = fit_sum(N)
    return N, P / P.sum(2, keepdims=True)


def measure(stream, K, eps, add0):
    y, g = plant(stream, K, eps)
    streams = (stream, stream, y)
    N, add = sum_of(streams, K)
    D, T = e81.table(streams, *e81.PARTS[1], (I, J), K), e81.table(streams, *e81.PARTS[2], (I, J), K)
    nxz = N.sum(2, keepdims=True)
    dev = [loss(D, (N + k * add) / (nxz + k)) for k in KAPPAS] + [loss(D, add)]
    best = int(np.argmin(dev))
    both = add if best == len(KAPPAS) else (N + KAPPAS[best] * add) / (nxz + KAPPAS[best])
    oracle = (1 - eps) * add0
    x, z = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
    oracle[x, z, g] += eps
    s = loss(T, add)
    return dict(share=eps, backoff=None if best == len(KAPPAS) else KAPPAS[best], planted=s - loss(T, oracle), reported=s - loss(T, both))


def run():
    if (EVID / "calibration.json").exists():
        raise SystemExit("Frozen calibration present")
    partial = EVID / "calibration_partial.jsonl"
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            rec = json.loads(line)
            done[rec["unit"]] = rec
    for name, (depth, company) in GRAINS.items():
        if all(f"{name}/{eps}" in done for eps in SHARES):
            continue
        t = time.time()
        stream, K, _ = e81.kinds(depth, company)
        _, add0 = sum_of((stream, stream, stream), K)
        for eps in SHARES:
            unit = f"{name}/{eps}"
            if unit in done:
                continue
            rec = dict(measure(stream, K, eps, add0), unit=unit, kinds=K, seconds=round(time.time() - t))
            with partial.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        del stream, add0


def assemble():
    out = EVID / "calibration.json"
    if out.exists():
        raise SystemExit("Frozen calibration present")
    done = {}
    for line in (EVID / "calibration_partial.jsonl").read_text().splitlines():
        rec = json.loads(line)
        done[rec["unit"]] = rec
    G = {}
    for name in GRAINS:
        rows = [done[f"{name}/{eps}"] for eps in SHARES]
        for r in rows:
            r["recovered"] = r["reported"] / r["planted"]
        level = None
        for k in range(len(rows) - 1, -1, -1):  # the smallest planted size from which at least half is reported at this and every larger share
            if rows[k]["recovered"] < 0.5:
                break
            level = rows[k]["planted"]
        G[name] = dict(kinds=rows[0]["kinds"], rows=rows, detection_level=level)
    P = dict(sharp_at_64_kinds=bool(G["T64"]["detection_level"] is not None and G["T64"]["detection_level"] < 0.002),
             blunt_at_the_bound_at_256_kinds=bool(G["T256"]["detection_level"] is not None and 0.002 <= G["T256"]["detection_level"] <= 0.02
                                                  and all(r["recovered"] < 0.5 for r in G["T256"]["rows"] if r["planted"] < 0.002)),
             never_over_reports=bool(all(r["reported"] <= r["planted"] + 0.001 for g in G.values() for r in g["rows"])))
    res = dict(protocol="references/interactions_finer_grain_calibration_protocol.md", pair=[I, J], shares=SHARES, grains=G, predictions=P)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for name, g in G.items():
        print(name, g["kinds"], "detection level", g["detection_level"])
        for r in g["rows"]:
            print("  eps %.4f planted %.5f reported %.5f recovered %.2f backoff %s" % (r["share"], r["planted"], r["reported"], r["recovered"], r["backoff"]))
    print(json.dumps(P, indent=1))


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
