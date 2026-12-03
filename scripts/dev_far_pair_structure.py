#!/usr/bin/env python3
"""Development, not a registered test: what is the pair interaction that E81 found between far signs made of?

E81 (references/interactions_finer_grain_result.md) found that at 247 kinds by topic a part of what two far
signs tell about the next needs both, 0.004 to 0.008 bits a sign as far as 64 signs back. Before a far part
of the learner is designed to hold it, this looks at where that part sits:

  1. by how alike the two far kinds are (the turns of the tree they share, from none to the same kind);
  2. whether the table of both is less sure or more sure than the sum (entropy of the two predictions):
     two signs of one topic are not two independent witnesses, and a sum counts them twice;
  3. how much of it one number for each context recovers, a sharpness beta(x, z) that scales the sum's
     log-probabilities, and how much one number for each distance in the tree recovers.

Fit and back-off stretches are E81's (2^28 tokens, then 2^22). Scores are on the 2^22 tokens after E81's test
stretch, which no registered test has read; E81's test stretch is not opened here.

    nice -n 19 python3 -W ignore scripts/dev_far_pair_structure.py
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

OUT = ROOT / "references/evidence/far_pair_structure"
FIT, DEV = e81.PARTS[0], e81.PARTS[1]
SCORE = (e81.TOTAL, e81.TOTAL + (1 << 22))  # after E81's test stretch
PAIRS = [(1, 2), (4, 6), (16, 24), (24, 32), (32, 48), (48, 64)]
DEPTH = 8
PULLS = [0.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0]


def kinds(depth, company, total):
    """As e81.kinds, over `total` tokens, and with each kind's code so that the turns two kinds share can be counted."""
    from ilm import mixer

    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    n = info["signs"]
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
    return stream, len(names), names // 64, np.minimum(names % 64, depth)


def shared_turns(codes, lengths, depth):
    """For every pair of kinds, the number of leading turns of the tree they share; depth + 1 for the same kind."""
    K = len(codes)
    out = np.zeros((K, K), np.int64)
    for d in range(1, depth + 1):
        top = codes >> (depth - d)
        out += ((top[:, None] == top[None, :]) & (lengths[:, None] >= d) & (lengths[None, :] >= d) & (out == d - 1))
    out[np.arange(K), np.arange(K)] = depth + 1
    return out


def sharpened(logadd, beta):
    z = beta[:, :, None] * logadd
    z -= z.max(2, keepdims=True)
    p = np.exp(z)
    return p / p.sum(2, keepdims=True)


def fit_sharpness(N, logadd, pull, group=None, rounds=30):
    """beta maximising sum N log softmax(beta * logadd) - pull/2 (beta - 1)^2, one for each context, or one for
    each group of contexts when `group` (an integer for each context) is given. Newton steps, damped."""
    K = N.shape[0]
    n = N.sum(2)
    beta = np.ones((K, K))
    for _ in range(rounds):
        p = sharpened(logadd, beta)
        mean = (p * logadd).sum(2)
        var = (p * logadd * logadd).sum(2) - mean * mean
        g = (N * logadd).sum(2) - n * mean
        h = n * var
        if group is None:
            step = (g - pull * (beta - 1)) / (h + pull + 1e-9)
        else:
            G = np.bincount(group.ravel(), weights=g.ravel())
            H = np.bincount(group.ravel(), weights=h.ravel())
            first = np.zeros(len(G))
            first[group.ravel()] = beta.ravel()
            step = ((G - pull * (first - 1)) / (H + pull + 1e-9))[group]
        beta = np.clip(beta + np.clip(step, -0.5, 0.5), 0.05, 4.0)
    return beta


def entropy(P):
    return -(P * np.log2(P)).sum(2)


def measure(stream, K, turns, i, j):
    streams = (stream, stream, stream)
    N = e81.table(streams, *FIT, (i, j), K) + 0.01
    D, T = e81.table(streams, *DEV, (i, j), K), e81.table(streams, *SCORE, (i, j), K)
    P, _ = fit_sum(N)
    add = P / P.sum(2, keepdims=True)
    del P
    nxz = N.sum(2, keepdims=True)
    dev = [loss(D, (N + k * add) / (nxz + k)) for k in KAPPAS] + [loss(D, add)]
    best = int(np.argmin(dev))
    both = add if best == len(KAPPAS) else (N + KAPPAS[best] * add) / (nxz + KAPPAS[best])
    m = T.sum()
    uni = N.sum((0, 1)) / N.sum()
    gain = (T * (np.log2(both) - np.log2(add))).sum(2)  # bits gained by the table of both, context by context
    out = dict(i=i, j=j, backoff=None if best == len(KAPPAS) else KAPPAS[best], needs_both=float(gain.sum() / m),
               told_by_both=float((T * (np.log2(both) - np.log2(uni))).sum() / m))
    w = T.sum(2)
    Hadd, Hboth = entropy(add), entropy(both)
    out["entropy_sum"] = float((w * Hadd).sum() / m)
    out["entropy_both"] = float((w * Hboth).sum() / m)
    rows = []
    for s in range(DEPTH + 2):
        sel = turns == s
        if not sel.any() or w[sel].sum() == 0:
            continue
        rows.append(dict(shared_turns=s, positions=float(w[sel].sum() / m), needs_both=float(gain[sel].sum() / m),
                         needs_both_a_position=float(gain[sel].sum() / w[sel].sum()),
                         entropy_sum=float((w[sel] * Hadd[sel]).sum() / w[sel].sum()), entropy_both=float((w[sel] * Hboth[sel]).sum() / w[sel].sum())))
    out["by_shared_turns"] = rows
    # one number for each context: a sharpness of the sum
    logadd = np.log(add)
    Dn = D.sum()
    fits = {}
    for name, group in (("context", None), ("shared_turns", turns)):
        tried = []
        for pull in PULLS:
            beta = fit_sharpness(N, logadd, pull, group)
            tried.append((float(-(D * np.log2(sharpened(logadd, beta))).sum() / Dn), pull, beta))
        l, pull, beta = min(tried, key=lambda r: r[0])
        sharp = sharpened(logadd, beta)
        rec = float((T * (np.log2(sharp) - np.log2(add))).sum() / m)
        fits[name] = dict(pull=pull, recovered=rec, share_of_needs_both=rec / out["needs_both"] if out["needs_both"] > 0 else None,
                          mean_sharpness=float((w * beta).sum() / m))
        if group is not None:
            fits[name]["sharpness"] = {int(s): float(beta[turns == s][0]) for s in range(DEPTH + 2) if (turns == s).any()}
        else:
            fits[name]["sharpness_same_kind"] = float((w * beta)[turns == DEPTH + 1].sum() / w[turns == DEPTH + 1].sum())
            fits[name]["sharpness_other"] = float((w * beta)[turns <= DEPTH].sum() / w[turns <= DEPTH].sum())
    out["sharpness"] = fits
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(note="development, not registered; scored on the 2^22 tokens after E81's test stretch", fit=list(FIT), backoff=list(DEV), score=list(SCORE), grains={})
    for name, company in (("topic", "far"), ("place", "near")):
        t = time.time()
        stream, K, codes, lengths = kinds(DEPTH, company, SCORE[1])
        turns = shared_turns(codes, lengths, DEPTH)
        rows = []
        for i, j in PAIRS:
            r = measure(stream, K, turns, i, j)
            r["seconds"] = round(time.time() - t)
            rows.append(r)
            print(name, json.dumps({k: v for k, v in r.items() if k != "by_shared_turns"}), flush=True)
            for q in r["by_shared_turns"]:
                print("   ", json.dumps(q), flush=True)
            res["grains"][name] = dict(kinds=K, pairs=rows)
            (OUT / "development.json").write_text(json.dumps(res, indent=1) + "\n")
        del stream


if __name__ == "__main__":
    main()
