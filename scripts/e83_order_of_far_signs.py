#!/usr/bin/env python3
"""E83 (references/order_of_far_signs_protocol.md): what the order of two past signs tells, by distance.

For two past places i < j: the table of the two kinds in order (E81's model) against the same table with
the two places made indistinguishable (the two signs as a bag). The difference of their losses on fresh
text is what a sum of images loses whatever the reading: the order.

    python3 scripts/e83_order_of_far_signs.py run     # every pair, saved as it finishes
    python3 scripts/e83_order_of_far_signs.py         # assemble result.json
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
from measure_interactions_by_distance import KAPPAS, far_vectors, fit_sum, loss  # noqa: E402

EVID = ROOT / "references/evidence/e83_order_of_far_signs"
FIT, DEV = e81.PARTS[0], e81.PARTS[1]
SCORE = (285212672, 289406976)
BLOCK = 1 << 16
PAIRS = [(1, 2), (2, 3), (4, 6), (8, 12), (16, 24), (24, 32), (32, 48), (48, 64)]
FAR = PAIRS[4:]
GRAINS = {"place": (8, "near"), "topic": (8, "far")}


def kinds(depth, company, total):
    """The kind of every token of the first `total` of the stream (uint16) and the number of kinds, as in E81."""
    from ilm import mixer

    n = json.loads((ROOT / "data/e65/tokens.json").read_text())["signs"]
    first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
    counts = np.bincount(first, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n) if company == "near" else far_vectors(first, n))
    bit, length = tree["bit"], tree["length"]
    code = np.zeros(n, np.int64)
    for d in range(depth):
        code = code * 2 + np.where(length > d, bit[:, d], 0)
    names, kind_of = np.unique(code * 64 + np.minimum(length, depth), return_inverse=True)
    ids = np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")
    stream = np.empty(total, np.uint16)
    for a in range(0, total, e81.CHUNK):
        stream[a : a + e81.CHUNK] = kind_of[np.asarray(ids[a : min(a + e81.CHUNK, total)])]
    return stream, len(names)


def backed_off(N, add, D):
    """The table N backed off to the sum `add`, at the strength the stretch D likes best (or the sum itself)."""
    n = N.sum(2, keepdims=True)
    dev = [loss(D, (N + k * add) / (n + k)) for k in KAPPAS] + [loss(D, add)]
    best = int(np.argmin(dev))
    return (add if best == len(KAPPAS) else (N + KAPPAS[best] * add) / (n + KAPPAS[best])), (None if best == len(KAPPAS) else KAPPAS[best])


def measure(stream, K, i, j):
    streams = (stream, stream, stream)
    N = e81.table(streams, *FIT, (i, j), K) + 0.01
    D = e81.table(streams, *DEV, (i, j), K)
    uni = N.sum((0, 1)) / N.sum()
    P, _ = fit_sum(N)
    add = P / P.sum(2, keepdims=True)
    in_order, k_order = backed_off(N, add, D)
    Ns = N + N.transpose(1, 0, 2)
    P, _ = fit_sum(Ns)
    P = 0.5 * (P + P.transpose(1, 0, 2))
    add_bag = P / P.sum(2, keepdims=True)
    del P
    as_bag, k_bag = backed_off(Ns, add_bag, D)
    t = np.arange(SCORE[0], SCORE[1])
    x, z, y = stream[t - i].astype(np.int64), stream[t - j].astype(np.int64), stream[t].astype(np.int64)
    per = {}
    for name, M in (("sum_in_order", add), ("sum_as_bag", add_bag), ("in_order", in_order), ("as_bag", as_bag)):
        per[name] = (-np.log2(M[x, z, y])).reshape(-1, BLOCK).mean(1)
    per["none"] = (-np.log2(uni[y])).reshape(-1, BLOCK).mean(1)

    def diff(a, b):
        d = per[a] - per[b]
        return dict(bits=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))))

    out = dict(i=i, j=j, backoff_in_order=k_order, backoff_as_bag=k_bag, loss={k: float(v.mean()) for k, v in per.items()},
               told_in_order=diff("none", "in_order"), order_tells=diff("as_bag", "in_order"), place_tells_in_a_sum=diff("sum_as_bag", "sum_in_order"),
               needs_both_in_order=diff("sum_in_order", "in_order"), needs_both_as_bag=diff("sum_as_bag", "as_bag"))
    out["share"] = out["order_tells"]["bits"] / out["told_in_order"]["bits"]
    return out


def run():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    partial = EVID / "partial.jsonl"
    done = set()
    if partial.exists():
        done = {json.loads(line)["unit"] for line in partial.read_text().splitlines()}
    for name, (depth, company) in GRAINS.items():
        if all(f"{name}/{i},{j}" in done for i, j in PAIRS):
            continue
        t = time.time()
        stream, K = kinds(depth, company, SCORE[1])
        for i, j in PAIRS:
            unit = f"{name}/{i},{j}"
            if unit in done:
                continue
            rec = dict(measure(stream, K, i, j), unit=unit, grain=name, kinds=K, seconds=round(time.time() - t))
            with partial.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        del stream


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    done = {}
    for line in (EVID / "partial.jsonl").read_text().splitlines():
        rec = json.loads(line)
        done[rec["unit"]] = rec
    G = {name: dict(kinds=done[f"{name}/1,2"]["kinds"], pairs=[done[f"{name}/{i},{j}"] for i, j in PAIRS]) for name in GRAINS}
    by = {name: {(q["i"], q["j"]): q for q in G[name]["pairs"]} for name in G}
    P = dict(
        near_order_tells_much=bool(all(by[g][(1, 2)]["share"] >= 0.20 for g in G)),
        it_falls_with_distance=bool(all(by[g][(1, 2)]["share"] > by[g][(4, 6)]["share"] > by[g][(16, 24)]["share"] for g in G)),
        far_by_place_order_tells_nothing=bool(all(by["place"][p]["share"] < 0.01 and by["place"][p]["order_tells"]["bits"] < 0.001 for p in FAR)),
        far_by_topic_order_tells_little=bool(all(by["topic"][p]["share"] < 0.02 and by["topic"][p]["order_tells"]["bits"] < 0.005 for p in FAR)),
    )
    D = dict(the_superposed_image_is_a_sufficient_record_of_two_far_signs=bool(P["far_by_place_order_tells_nothing"] and P["far_by_topic_order_tells_little"]))
    res = dict(protocol="references/order_of_far_signs_protocol.md", fit=list(FIT), backoff=list(DEV), score=list(SCORE), grains=G, predictions=P, decisions=D)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for name in G:
        print(name, G[name]["kinds"], "kinds")
        for q in G[name]["pairs"]:
            print("  (%d,%d) told %.4f; order tells %.4f +- %.4f (%.1f%%); place in a sum %.4f; needs both: in order %.4f, as a bag %.4f" % (
                q["i"], q["j"], q["told_in_order"]["bits"], q["order_tells"]["bits"], q["order_tells"]["se"], 100 * q["share"],
                q["place_tells_in_a_sum"]["bits"], q["needs_both_in_order"]["bits"], q["needs_both_as_bag"]["bits"]))
    print(json.dumps(P, indent=1))
    print(json.dumps(D, indent=1))


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
