"""E14d (references/counts_cache_induction_protocol.md, addendum): longest-match
induction with recency.

The induction expert uses the longest earlier occurrence of the last k symbols
(k up to 12); the mixture weights depend on the match-length class; among the
longest matches the r-th most recent gets weight lambda^r. Two settings: the
E14 window (at most 63 preceding symbols of the 64-symbol window) and a sliding
history of 1,024 symbols.
Usage: python3 scripts/e14d_longest_match.py zh|cuneiform
Writes references/evidence/e14/{script}_longest_match.json.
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
import e14b_history_length as hb  # noqa: E402
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402
from summarize_e4 import boot  # noqa: E402

KMAX, CHUNK = 12, 2048
LAMBDAS = [1.0, 0.5, 0.0]
CLASS = np.array([0, 1, 2, 3, 4, 5, 5, 6, 6, 6, 7, 7, 7])  # match length -> class
N_CLASS = 8


def features(s, L, window):
    """Cache and longest-match induction target probabilities for every target of
    the stream. `window`: the history is cut at the start of the target's
    64-symbol window (the E14 setting); otherwise it is the previous L symbols."""
    s = s.astype(np.int32)
    n = len(s) - 1
    cache = {r: np.zeros(n) for r in e14.RHOS}
    ind = {lam: np.zeros(n) for lam in LAMBDAS}
    klen = np.zeros(n, np.int8)
    dist = (L - 1 - np.arange(L)).astype(np.float64)
    for a in range(1, n + 1, CHUNK):
        t = np.arange(a, min(n + 1, a + CHUNK))
        lo = ((t - 1) // e14.CTX) * e14.CTX if window else np.zeros_like(t)
        idx = t[:, None] - L + np.arange(L)[None]
        valid = idx >= lo[:, None]
        H = np.where(valid, s[np.maximum(idx, 0)], -1)
        y = s[t][:, None]
        eq = (H == y) & valid
        for r in e14.RHOS:
            w = (r ** dist)[None] * valid
            cache[r][t - 1] = (eq * w).sum(1) / w.sum(1)
        # match length at every continuation column c (the symbols before it against the symbols before the target)
        M = np.zeros((len(t), L), np.int8)
        alive = np.ones((len(t), L), bool)
        for j in range(KMAX):
            prev = np.full((len(t), L), -2, np.int32)
            prev[:, j + 1 :] = H[:, : L - j - 1]
            ok = np.zeros((len(t), L), bool)
            ok[:, j + 1 :] = valid[:, : L - j - 1]
            alive &= ok & (prev == s[np.maximum(t - 1 - j, 0)][:, None]) & (t - 1 - j >= lo)[:, None]
            M += alive
        M *= valid
        best = M.max(1)
        sel = (M == best[:, None]) & (best[:, None] > 0)
        rank = np.cumsum(sel[:, ::-1], 1)[:, ::-1] - 1  # 0 for the most recent of the longest matches
        hit = eq
        for lam in LAMBDAS:
            w = sel * (lam ** rank if lam > 0 else (rank == 0))
            tot = w.sum(1)
            ind[lam][t - 1] = np.where(tot > 0, (w * hit).sum(1) / np.maximum(tot, 1e-300), 0.0)
        klen[t - 1] = best
    return dict(cache=cache, ind=ind, klen=klen)


def kn_window(mem, s):
    return e14.kn_target_probs(mem, e14.windows(s)).reshape(-1)


def fit(feat, n_omega):
    cls = CLASS[feat["klen"]]
    best = None
    for eps in e14.EPS:
        a0 = (1 - eps) * feat["kn"] + eps / n_omega
        for rho in e14.RHOS:
            for lam in LAMBDAS:
                weights, total = {}, 0.0
                for c in range(N_CLASS):
                    m = cls == c
                    if not m.any():
                        weights[c] = [1.0, 0.0] if c == 0 else [1.0, 0.0, 0.0]
                        continue
                    comps = [a0[m], feat["cache"][rho][m]] + ([feat["ind"][lam][m]] if c > 0 else [])
                    A = np.stack(comps, 1)
                    w = e14.em(A)
                    weights[c] = w.tolist()
                    total += -np.log2(A @ w).sum()
                score = total / len(a0)
                if best is None or score < best["dev_bits"]:
                    best = dict(eps=eps, rho=rho, lam=lam, weights=weights, dev_bits=float(score))
    return best


def apply(feat, par, n_omega):
    cls = CLASS[feat["klen"]]
    a0 = (1 - par["eps"]) * feat["kn"] + par["eps"] / n_omega
    q = np.zeros_like(a0)
    for c in range(N_CLASS):
        m = cls == c
        if not m.any():
            continue
        comps = [a0[m], feat["cache"][par["rho"]][m]] + ([feat["ind"][par["lam"]][m]] if c > 0 else [])
        q[m] = np.stack(comps, 1) @ np.array(par["weights"][c])
    return -np.log2(q)


def main(script):
    D = e14.DIRS[script]
    out = e14.EVID / f"{script}_longest_match.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    train, dev, test = (np.load(D / f"{k}.npy") for k in ("train", "dev", "test"))
    art = np.load(D / "test_article.npy")[1:]
    n_omega = len(np.load(D / "counts.npy"))
    mem = RunMemory.build([train.astype(np.int64) + 2], n_omega + 2).modified_kn(prune_orders=())
    res = dict(protocol="references/counts_cache_induction_protocol.md (addendum E14d)", script=script, settings={})
    e14_bits = np.load(e14.EVID / f"{script}_targets.npz")["full"].astype(np.float64)
    hist = json.loads((e14.EVID / f"{script}_history.json").read_text())
    for name, L, window in (("window", 64, True), ("sliding_1024", 1024, False)):
        kn_dev = kn_window(mem, dev) if window else hb.kn_probs(mem, dev)
        kn_test = kn_window(mem, test) if window else hb.kn_probs(mem, test)
        c0 = time.process_time()
        fd = dict(kn=kn_dev, **features(dev, L, window))
        par = fit(fd, n_omega)
        fit_cpu = time.process_time() - c0
        c0 = time.process_time()
        ft = dict(kn=kn_test, **features(test, L, window))
        bits = apply(ft, par, n_omega)
        infer_cpu = time.process_time() - c0
        row = dict(eps=par["eps"], rho=par["rho"], lam=par["lam"], weights=par["weights"], dev_bits=par["dev_bits"],
                   test_bits=float(bits.mean()), fit_cpu_seconds=round(fit_cpu, 1), inference_cpu_seconds=round(infer_cpu, 1),
                   match_class_share={str(c): float((CLASS[ft["klen"]] == c).mean()) for c in range(N_CLASS)},
                   bits_by_match_class={str(c): float(bits[CLASS[ft["klen"]] == c].mean()) for c in range(N_CLASS) if (CLASS[ft["klen"]] == c).any()})
        if window:
            row["e14_bits"] = float(e14_bits.mean())
            row["minus_e14"] = boot(bits - e14_bits[: len(bits)], art[: len(bits)], np.ones(len(bits), bool))
        else:
            row["e14b_bits_at_1024"] = hist["lengths"]["1024"]["test_bits"]["all"]
        res["settings"][name] = row
        np.save(e14.EVID / f"{script}_longest_match_{name}.npy", bits.astype(np.float32))
        print(name, json.dumps({k: v for k, v in row.items() if k not in ("weights",)}), flush=True)
    res["adopt"] = bool(res["settings"]["window"]["minus_e14"]["hi"] < 0)
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
