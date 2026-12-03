#!/usr/bin/env python3
"""E81 (references/interactions_finer_grain_protocol.md): do far signs still add at a finer
grain, and for three signs?

The measurement of scripts/measure_interactions_by_distance.py on MiniMind's token stream,
with the fitting stretch eight times longer (2^28 tokens), kinds at eight turns of the tree
(about 256) beside the six of the frozen measurement, a floor from a permuted farther sign,
and three past signs at 32 kinds.

    python3 scripts/e81_interactions_finer_grain.py run     # every pair and triple, saved as it finishes
    python3 scripts/e81_interactions_finer_grain.py         # assemble result.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from measure_interactions_by_distance import KAPPAS, far_vectors, fit_sum, loss  # noqa: E402

EVID = ROOT / "references/evidence/e81_interactions_finer_grain"
FIT, DEV, TEST = 1 << 28, 1 << 22, 1 << 22
TOTAL = FIT + DEV + TEST
PARTS = ((0, FIT), (FIT, FIT + DEV), (FIT + DEV, TOTAL))
PAIRS = [(1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 48), (48, 64)]
TRIPLES = [(1, 2, 3), (1, 2, 4), (1, 4, 8), (1, 8, 16), (1, 16, 32), (4, 8, 16), (8, 16, 32), (16, 32, 64)]
GRAINS = {"T64": (6, "near"), "T256": (8, "near"), "P256": (8, "far")}
THREE = {"place32": (5, "near"), "topic32": (5, "far")}
NEAR, FAR = PAIRS[:5], PAIRS[7:]
FAR_TRIPLES = [(1, 16, 32), (8, 16, 32), (16, 32, 64)]
CHUNK = 1 << 24
_trees = {}


def kinds(depth, company):
    """The kind of every token of the stream (uint16) and the number of kinds: the first `depth` turns of each
    token's path in the tree by likeness, as in the frozen measurement."""
    from ilm import mixer

    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    n = info["signs"]
    if company not in _trees:
        first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
        counts = np.bincount(first, minlength=n)
        _trees[company] = (counts, mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n) if company == "near" else far_vectors(first, n)))
    counts, tree = _trees[company]
    bit, length = tree["bit"], tree["length"]
    code = np.zeros(n, np.int64)
    for d in range(depth):
        code = code * 2 + np.where(length > d, bit[:, d], 0)
    names, kind_of = np.unique(code * 64 + np.minimum(length, depth), return_inverse=True)
    ids = np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")
    stream = np.empty(TOTAL, np.uint16)
    for a in range(0, TOTAL, CHUNK):
        stream[a : a + CHUNK] = kind_of[np.asarray(ids[a : min(a + CHUNK, TOTAL)])]
    mass = np.bincount(kind_of, weights=counts, minlength=len(names))
    return stream, len(names), dict(kinds=len(names), turns=depth, company=company, largest_kind_share=float(mass.max() / mass.sum()))


def table(streams, lo, hi, back, K):
    """Counts of (signs at the distances `back`, next sign) for next-sign positions lo <= t < hi.
    `streams[k]` is the stream read at distance back[k]; the last stream is that of the next sign."""
    cells = K ** (len(back) + 1)
    out = np.zeros(cells, np.float64)
    t0 = max(lo, max(back))
    for a in range(t0, hi, CHUNK):
        b = min(a + CHUNK, hi)
        idx = np.zeros(b - a, np.int64)
        for s, d in zip(streams[:-1], back):
            idx = idx * K + s[a - d : b - d]
        idx = idx * K + streams[-1][a:b]
        out += np.bincount(idx, minlength=cells)
    return out.reshape((K,) * (len(back) + 1))


def pair(streams, i, j, K):
    N = table(streams, *PARTS[0], (i, j), K) + 0.01
    D, T = table(streams, *PARTS[1], (i, j), K), table(streams, *PARTS[2], (i, j), K)
    uni = N.sum((0, 1)) / N.sum()
    P, rounds = fit_sum(N)
    add = P / P.sum(2, keepdims=True)
    del P
    nxz = N.sum(2, keepdims=True)
    dev = []
    for k in KAPPAS:
        dev.append(loss(D, (N + k * add) / (nxz + k)))
    dev.append(loss(D, add))
    best = int(np.argmin(dev))
    both = add if best == len(KAPPAS) else (N + KAPPAS[best] * add) / (nxz + KAPPAS[best])
    m = T.sum()
    none = float(-(T.sum((0, 1)) * np.log2(uni)).sum() / m)
    out = dict(i=i, j=j, rounds=rounds, backoff=None if best == len(KAPPAS) else KAPPAS[best], none=none, sum=loss(T, add), both=loss(T, both))
    d = np.log2(both) - np.log2(add)
    mean = float((T * d).sum() / m)
    out["needs_both"] = out["sum"] - out["both"]
    out["needs_both_se"] = float(np.sqrt(max((T * (d - mean) ** 2).sum() / m, 0.0) / m))
    out["told_by_both"] = out["none"] - out["both"]
    out["share"] = out["needs_both"] / out["told_by_both"]
    return out


def fit_margins(N, keep, rounds=400, tol=1e-9):
    """The joint model that has the margins of N over each set of axes in `keep` and no other term
    (iterative proportional fitting)."""
    axes = tuple(range(N.ndim))
    P = np.full_like(N, N.sum() / N.size)
    drop = [tuple(a for a in axes if a not in k) for k in keep]
    target = [N.sum(d, keepdims=True) for d in drop]
    for r in range(rounds):
        worst = 0.0
        for d, t in zip(drop, target):
            m = P.sum(d, keepdims=True)
            worst = max(worst, float(np.abs(m - t).max()))
            P *= t / m
        if worst < tol * N.sum():
            break
    return P, r + 1


def triple(streams, back, K):
    N = table(streams, *PARTS[0], back, K) + 0.01
    D, T = table(streams, *PARTS[1], back, K), table(streams, *PARTS[2], back, K)
    uni = N.sum((0, 1, 2)) / N.sum()
    cond = lambda P: P / P.sum(3, keepdims=True)
    S, rs = fit_margins(N, [(0, 3), (1, 3), (2, 3), (0, 1, 2)])
    add = cond(S)
    Q, rq = fit_margins(N, [(0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2)])
    prs = cond(Q)
    del S, Q
    nctx = N.sum(3, keepdims=True)
    dev = [loss(D, (N + k * prs) / (nctx + k)) for k in KAPPAS] + [loss(D, prs)]
    best = int(np.argmin(dev))
    every = prs if best == len(KAPPAS) else (N + KAPPAS[best] * prs) / (nctx + KAPPAS[best])
    m = T.sum()
    none = float(-(T.sum((0, 1, 2)) * np.log2(uni)).sum() / m)

    def se(a, b):
        d = np.log2(a) - np.log2(b)
        mean = float((T * d).sum() / m)
        return float(np.sqrt(max((T * (d - mean) ** 2).sum() / m, 0.0) / m))

    out = dict(back=list(back), rounds=[rs, rq], backoff=None if best == len(KAPPAS) else KAPPAS[best], none=none,
               sum=loss(T, add), pairs=loss(T, prs), all=loss(T, every))
    out["told_by_three"] = out["none"] - out["all"]
    out["a_sum_cannot_tell"] = out["sum"] - out["all"]
    out["a_sum_cannot_tell_se"] = se(every, add)
    out["needs_all_three"] = out["pairs"] - out["all"]
    out["needs_all_three_se"] = se(every, prs)
    out["share_a_sum_cannot_tell"] = out["a_sum_cannot_tell"] / out["told_by_three"]
    out["share_needs_all_three"] = out["needs_all_three"] / out["told_by_three"]
    return out


def run():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    done_path = EVID / "partial.jsonl"
    done = {}
    if done_path.exists():
        for line in done_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["unit"]] = rec

    def save(unit, rec):
        rec = dict(rec, unit=unit)
        with done_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

    for name, (depth, company) in GRAINS.items():
        units = [f"{name}/{tag}/{i}-{j}" for tag in ("text", "floor") for i, j in PAIRS]
        if all(u in done for u in units):
            continue
        t = time.time()
        stream, K, info = kinds(depth, company)
        if f"{name}/info" not in done:
            save(f"{name}/info", info)
        shuffled = np.random.default_rng(0).permutation(stream)
        for tag, far in (("text", stream), ("floor", shuffled)):
            for i, j in PAIRS:
                if f"{name}/{tag}/{i}-{j}" not in done:
                    save(f"{name}/{tag}/{i}-{j}", dict(pair((stream, far, stream), i, j, K), seconds=round(time.time() - t)))
        del stream, shuffled
    for name, (depth, company) in THREE.items():
        units = [f"{name}/{'-'.join(map(str, b))}" for b in TRIPLES]
        if all(u in done for u in units):
            continue
        t = time.time()
        stream, K, info = kinds(depth, company)
        if f"{name}/info" not in done:
            save(f"{name}/info", info)
        for b in TRIPLES:
            u = f"{name}/{'-'.join(map(str, b))}"
            if u not in done:
                save(u, dict(triple((stream, stream, stream, stream), b, K), seconds=round(time.time() - t)))
        del stream


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    done = {}
    for line in (EVID / "partial.jsonl").read_text().splitlines():
        rec = json.loads(line)
        done[rec.pop("unit")] = rec
    need = [f"{g}/{tag}/{i}-{j}" for g in GRAINS for tag in ("text", "floor") for i, j in PAIRS] + [f"{g}/{'-'.join(map(str, b))}" for g in THREE for b in TRIPLES]
    missing = [u for u in need if u not in done]
    if missing:
        raise SystemExit(f"{len(missing)} units missing, first {missing[0]}")
    G = {g: dict(info=done[f"{g}/info"], pairs=[done[f"{g}/text/{i}-{j}"] for i, j in PAIRS], floor=[done[f"{g}/floor/{i}-{j}"] for i, j in PAIRS]) for g in GRAINS}
    H = {g: dict(info=done[f"{g}/info"], triples=[done[f"{g}/{'-'.join(map(str, b))}"] for b in TRIPLES]) for g in THREE}
    at = lambda g, which: [r for r in G[g]["pairs"] if (r["i"], r["j"]) in which]
    tri = lambda g, which: [r for r in H[g]["triples"] if tuple(r["back"]) in which]
    far_ok = lambda g: bool(all(r["share"] < 0.05 and r["needs_both"] < 0.005 for r in at(g, FAR)))
    P = dict(
        bridge=bool(all(0.15 <= r["share"] <= 0.60 for r in at("T64", NEAR)) and all(r["share"] < 0.03 for r in at("T64", FAR))),
        near_signs_interact_at_256=bool(all(r["share"] >= 0.20 for r in at("T256", NEAR))),
        far_signs_add_at_256_by_place=far_ok("T256"),
        far_signs_add_at_256_by_topic=far_ok("P256"),
        floor=bool(all(abs(r["needs_both"]) <= 0.001 for g in GRAINS for r in G[g]["floor"])),
        three_near_need_all_three_and_three_far_do_not=bool(
            tri("place32", [(1, 2, 3)])[0]["share_needs_all_three"] >= 0.10
            and all(r["share_needs_all_three"] < 0.03 for g in THREE for r in tri(g, FAR_TRIPLES))),
    )
    D = dict(far_signs_add_at_256_kinds=bool(P["far_signs_add_at_256_by_place"] and P["far_signs_add_at_256_by_topic"] and P["floor"]),
             a_sum_is_enough_for_three_far_signs_at_32_kinds=bool(all(r["share_needs_all_three"] < 0.03 for g in THREE for r in tri(g, FAR_TRIPLES))))
    res = dict(protocol="references/interactions_finer_grain_protocol.md", stream="data/e65/tokens.raw", fit=FIT, dev=DEV, test=TEST,
               pairs_measured=PAIRS, triples_measured=TRIPLES, grains=G, three_signs=H, predictions=P, decisions=D)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for g in GRAINS:
        print(g, G[g]["info"]["kinds"], [(r["i"], r["j"], round(r["told_by_both"], 4), round(r["needs_both"], 4), round(r["share"], 3)) for r in G[g]["pairs"]])
        print(g, "floor", [round(r["needs_both"], 5) for r in G[g]["floor"]])
    for g in THREE:
        print(g, [(r["back"], round(r["told_by_three"], 4), round(r["a_sum_cannot_tell"], 4), round(r["needs_all_three"], 4)) for r in H[g]["triples"]])
    print(json.dumps(dict(predictions=P, decisions=D), indent=1))


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
