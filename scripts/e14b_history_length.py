"""E14b (references/counts_cache_induction_protocol.md, addendum): the count
system against the length L of the history it may copy from.

Each target is predicted from the previous L symbols of the stream (L in 64,
256, 1024, 4096), with the Kneser-Ney context taken from the true previous
three symbols. Weights, eps and rho are fitted on the development stream for
each L, exactly as in E14.
Usage: python3 scripts/e14b_history_length.py zh|cuneiform
Writes references/evidence/e14/{script}_history.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402

LENGTHS = [64, 256, 1024, 4096]
CHUNK = 2048


def kn_probs(mem, s):
    S = s.astype(np.int64) + 2
    t = np.arange(1, len(S))
    cols = [np.where(t - k >= 0, S[np.maximum(t - k, 0)], BOS) for k in (3, 2, 1)]
    return mem.prob(np.stack(cols, 1), S[t])


def features(mem, s, L):
    s = s.astype(np.int32)
    n = len(s) - 1
    cache = {r: np.zeros(n) for r in e14.RHOS}
    ind, klen = np.zeros(n), np.zeros(n, np.int8)
    dist = (L - 1 - np.arange(L)).astype(np.float64)
    wts = {r: r ** dist for r in e14.RHOS}
    for a in range(1, n + 1, CHUNK):
        t = np.arange(a, min(n + 1, a + CHUNK))
        idx = t[:, None] - L + np.arange(L)[None]
        valid = idx >= 0
        H = np.where(valid, s[np.maximum(idx, 0)], -1)
        y = s[t][:, None]
        eq = H == y
        for r in e14.RHOS:
            cache[r][t - 1] = (eq * wts[r]).sum(1) / (valid * wts[r]).sum(1)
        hit = eq[:, 1:]  # continuation columns 1..L-1 equal the target
        m1 = (H[:, :-1] == s[t - 1][:, None]) & valid[:, :-1]
        n1 = m1.sum(1)
        p = np.where(n1 > 0, (m1 & hit).sum(1) / np.maximum(n1, 1), 0.0)
        k = (n1 > 0).astype(np.int8)
        m2 = m1[:, 1:] & (H[:, :-2] == s[np.maximum(t - 2, 0)][:, None]) & valid[:, :-2] & (t >= 2)[:, None]
        n2 = m2.sum(1)
        has = n2 > 0
        p = np.where(has, (m2 & hit[:, 1:]).sum(1) / np.maximum(n2, 1), p)
        k = np.where(has, 2, k)
        m3 = m2[:, 1:] & (H[:, :-3] == s[np.maximum(t - 3, 0)][:, None]) & valid[:, :-3] & (t >= 3)[:, None]
        n3 = m3.sum(1)
        has = n3 > 0
        p = np.where(has, (m3 & hit[:, 2:]).sum(1) / np.maximum(n3, 1), p)
        k = np.where(has, 3, k)
        ind[t - 1], klen[t - 1] = p, k
    return dict(cache=cache, ind=ind, klen=klen)


def main(script):
    D = e14.DIRS[script]
    out = e14.EVID / f"{script}_history.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    train, dev, test = (np.load(D / f"{k}.npy") for k in ("train", "dev", "test"))
    counts = np.load(D / "counts.npy")
    art = np.load(D / "test_article.npy")[1:]
    n_omega = len(counts)
    mem = RunMemory.build([train.astype(np.int64) + 2], n_omega + 2).modified_kn(prune_orders=())
    kn_dev, kn_test = kn_probs(mem, dev), kn_probs(mem, test)
    y = test[1:]
    cnt = counts[y]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    res = dict(protocol="references/counts_cache_induction_protocol.md (addendum E14b)", script=script, lengths={})
    base = e14.fit(dict(kn=kn_dev, klen=np.zeros(len(kn_dev), np.int8)), n_omega, use_cache=False, use_ind=False)
    bits_kn = e14.apply(dict(kn=kn_test, klen=np.zeros(len(kn_test), np.int8)), base, n_omega)
    res["kn_alone"] = {b: float(bits_kn[m].mean()) for b, m in masks.items() if m.any()}
    bits = {}
    for L in LENGTHS:
        fd = dict(kn=kn_dev, **features(mem, dev, L))
        par = e14.fit(fd, n_omega)
        c0 = time.process_time()
        ft = dict(kn=kn_test, **features(mem, test, L))
        infer = time.process_time() - c0
        bits[L] = e14.apply(ft, par, n_omega)
        res["lengths"][str(L)] = dict(
            eps=par["eps"], rho=par["rho"], weights=par["weights"], dev_bits=par["dev_bits"],
            test_bits={b: float(bits[L][m].mean()) for b, m in masks.items() if m.any()},
            match_length_share={str(k): float((ft["klen"] == k).mean()) for k in range(4)},
            inference_cpu_seconds=round(infer, 2))
        print(L, json.dumps(res["lengths"][str(L)]["test_bits"]), "infer cpu", round(infer, 1), flush=True)
    res["paired_4096_minus_64"] = {b: boot(bits[4096] - bits[64], art, m) for b, m in masks.items()}
    res["paired_4096_minus_kn"] = {b: boot(bits[4096] - bits_kn, art, m) for b, m in masks.items()}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "lengths"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
