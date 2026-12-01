"""Development (not a registered test): does the text hold, for a passage of the slice, an earlier passage like it?
Each passage (a line) of MiniMind's token stream before the slice is reduced to the set of its content tokens (not among
the 200 most frequent) and a MinHash signature of 16 values; signatures are banded (8 bands of 2) to find candidates,
and for each passage of the slice the earlier passage with the highest Jaccard overlap of content tokens is kept. For the
slice's tokens: how many stand in such a passage although they are new to their own passage, and what the token learner
of E65 and MiniMind paid for them. If many new tokens are foreseen by a similar earlier passage, a memory of passages
addressed by their content is worth building.
    python3 scripts/dev_similar_passages.py
"""

import json
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "data/e65"
OUT = ROOT / "references/evidence/minimind_baseline/similar_passages.json"
H, BANDS, MIN_CONTENT = 16, 8, 3


@njit(cache=True)
def band_keys(ids, end, line, content, seeds):
    """For every passage before `end`: its start, its number of distinct content tokens, and the keys of its MinHash bands."""
    n = 0
    for t in range(end):
        if ids[t] == line:
            n += 1
    starts = np.zeros(n + 1, np.int64)
    keys = np.zeros((n + 1, BANDS), np.uint64)
    size = np.zeros(n + 1, np.int32)
    sig = np.full(H, np.uint64(0xFFFFFFFFFFFFFFFF))
    p = 0
    seen = np.zeros(content.shape[0], np.int64) - 1
    for t in range(end):
        x = ids[t]
        if content[x] == 1 and seen[x] != p:
            seen[x] = p
            size[p] += 1
            for h in range(H):
                v = (np.uint64(x + 1) * seeds[h]) ^ (seeds[h] >> np.uint64(17))
                v = v * np.uint64(0x9E3779B97F4A7C15)
                v ^= v >> np.uint64(29)
                if v < sig[h]:
                    sig[h] = v
        if x == line or t == end - 1:
            for b in range(BANDS):
                k = np.uint64(0x51ED27 + b)
                for h in range(b * (H // BANDS), (b + 1) * (H // BANDS)):
                    k = (k ^ sig[h]) * np.uint64(0xC2B2AE3D27D4EB4F)
                    k ^= k >> np.uint64(31)
                keys[p, b] = k
            for h in range(H):
                sig[h] = np.uint64(0xFFFFFFFFFFFFFFFF)
            if x == line and p < n:
                p += 1
                starts[p] = t + 1
    return starts[:p + 1], keys[:p + 1], size[:p + 1]


def main():
    t0 = time.process_time()
    info = json.loads((E / "tokens.json").read_text())
    s0, T, line = info["slice_start"], info["tokens"], info["line_end_token"]
    ids = np.memmap(E / "tokens.raw", dtype=np.int64, mode="r")
    first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
    counts = np.bincount(first, minlength=info["signs"])
    content = np.zeros(info["signs"], np.int64)
    content[np.argsort(-counts)[200:]] = 1
    seeds = np.random.default_rng(20261201).integers(1, 2**63, size=H, dtype=np.uint64) | np.uint64(1)
    starts, keys, size = band_keys(np.asarray(ids[:T]), T, line, content, seeds)
    is_slice = starts >= s0
    earlier = np.flatnonzero(~is_slice & (size >= MIN_CONTENT))
    queries = np.flatnonzero(is_slice & (size >= MIN_CONTENT))
    cand = {}
    for b in range(BANDS):
        k = keys[earlier, b]
        order = np.argsort(k, kind="stable")
        ks, rows = k[order], earlier[order]
        for q in queries:
            lo, hi = np.searchsorted(ks, keys[q, b], "left"), np.searchsorted(ks, keys[q, b], "right")
            if hi > lo:
                cand.setdefault(int(q), set()).update(int(r) for r in rows[max(lo, hi - 50) : hi])
        del k, order, ks, rows
    ends = np.append(starts[1:], T)
    toks = lambda r: np.asarray(ids[starts[r] : ends[r]])
    cset = lambda a: set(int(x) for x in a if content[x] == 1)
    best = {}
    for q, rs in cand.items():
        a = cset(toks(q))
        sc = [(len(a & b) / len(a | b), r) for r in rs for b in [cset(toks(r))] if a | b]
        if sc:
            best[q] = max(sc)
    bm = np.load(E / "token_bits.npy", mmap_mode="r")[s0:T].astype(np.float64)
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    te = np.asarray(ids[s0:T])
    groups = {"no similar passage": [], "similar (overlap 0.3 to 0.6)": [], "very similar (overlap 0.6 or more)": []}
    new_in_similar, new_not = [], []
    for q in np.flatnonzero(is_slice):
        a, b = starts[q] - s0, ends[q] - s0
        j, r = best.get(int(q), (0.0, -1))
        g = "very similar (overlap 0.6 or more)" if j >= 0.6 else ("similar (overlap 0.3 to 0.6)" if j >= 0.3 else "no similar passage")
        groups[g].extend(range(a, b))
        if j >= 0.3:
            other = set(int(x) for x in toks(r))
            seen = set()
            for i in range(a, b):
                x = int(te[i])
                if x not in seen:
                    (new_in_similar if x in other else new_not).append(i)
                seen.add(x)
    stat = lambda ix: dict(share_of_tokens=len(ix) / len(te), learner_bits_per_token=float(bm[ix].mean()) if ix else 0.0, network_bits_per_token=float(bn[ix].mean()) if ix else 0.0)
    res = dict(passages_before=int((~is_slice).sum()), passages_in_slice=int(is_slice.sum()), slice_passages_with_a_candidate=len(cand), minhash=H, bands=BANDS,
               by_similarity={g: stat(ix) for g, ix in groups.items()},
               tokens_new_to_their_passage_in_a_similar_passage=dict(standing_in_the_similar_passage=stat(new_in_similar), not_standing_in_it=stat(new_not)),
               cpu_seconds=round(time.process_time() - t0, 1))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
