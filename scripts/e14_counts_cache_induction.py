"""E14 (references/counts_cache_induction_protocol.md): a Kneser-Ney memory, a
page cache and exact-match induction, mixed with weights fitted by EM on the
development stream. No gradient step and no neural network.

Each target is predicted from at most the 63 preceding symbols of its
64-symbol window, the information the E4 transformers see.
Usage: python3 scripts/e14_counts_cache_induction.py zh|cuneiform
Writes references/evidence/e14/{script}.json and {script}_targets.npz.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402

CTX = 64
EVID = ROOT / "references/evidence/e14"
DIRS = {"zh": ROOT / "data/zh_glyph", "cuneiform": ROOT / "data/cuneiform"}
EPS = [1e-6, 1e-5, 1e-4, 1e-3]
RHOS = [1.0, 0.98, 0.95, 0.9]
EM_ITERS = 200


def windows(stream):
    n = (len(stream) - 1) // CTX
    return np.stack([stream[k * CTX : k * CTX + CTX + 1] for k in range(n)]).astype(np.int64)


def kn_target_probs(mem, W):
    """q_KN(target | up to 3 previous symbols of the window); ids are shifted by 2 in the memory."""
    S = W + 2
    out = np.zeros((len(W), CTX))
    for j in range(1, CTX + 1):
        cols = [S[:, j - k] if j - k >= 0 else np.full(len(W), BOS) for k in (3, 2, 1)]
        out[:, j - 1] = mem.prob(np.stack(cols, 1), S[:, j])
    return out


def cache_induction(W):
    """Target probabilities under the page cache (one array per rho) and under
    exact-match induction, with the match length used (0 = no match)."""
    n = len(W)
    cache = {r: np.zeros((n, CTX)) for r in RHOS}
    ind = np.zeros((n, CTX))
    klen = np.zeros((n, CTX), np.int8)
    for j in range(1, CTX + 1):
        y = W[:, j : j + 1]
        eq = W[:, :j] == y
        dist = (j - 1 - np.arange(j)).astype(np.float64)
        for r in RHOS:
            wts = r ** dist
            cache[r][:, j - 1] = (eq * wts).sum(1) / wts.sum()
        if j < 2:
            continue
        m1 = W[:, 0 : j - 1] == W[:, j - 1 : j]  # index a <-> earlier position i = a + 1
        hit = W[:, 1:j] == y  # continuation W[:, i] equals the target
        n1 = m1.sum(1)
        p, k = np.where(n1 > 0, (m1 & hit).sum(1) / np.maximum(n1, 1), 0.0), (n1 > 0).astype(np.int8)
        if j >= 3:
            m2 = m1[:, 1:] & (W[:, 0 : j - 2] == W[:, j - 2 : j - 1])  # i = a + 2
            n2 = m2.sum(1)
            has = n2 > 0
            p = np.where(has, (m2 & hit[:, 1:]).sum(1) / np.maximum(n2, 1), p)
            k = np.where(has, 2, k)
            if j >= 4:
                m3 = m2[:, 1:] & (W[:, 0 : j - 3] == W[:, j - 3 : j - 2])  # i = a + 3
                n3 = m3.sum(1)
                has = n3 > 0
                p = np.where(has, (m3 & hit[:, 2:]).sum(1) / np.maximum(n3, 1), p)
                k = np.where(has, 3, k)
        ind[:, j - 1], klen[:, j - 1] = p, k
    return cache, ind, klen


def em(A):
    """Maximum-likelihood mixture weights for component likelihoods A (positions x components)."""
    w = np.full(A.shape[1], 1.0 / A.shape[1])
    for _ in range(EM_ITERS):
        r = A * w
        r /= r.sum(1, keepdims=True)
        w = r.mean(0)
    return w


def fit(feat, n_omega, use_cache=True, use_ind=True):
    """Choose eps, rho and the per-match-length weights on the development features."""
    best = None
    for eps in EPS:
        a0 = (1 - eps) * feat["kn"] + eps / n_omega
        for rho in (RHOS if use_cache else [1.0]):
            weights, total = {}, 0.0
            for k in range(4):
                m = feat["klen"] == k
                comps = [a0[m]]
                if use_cache:
                    comps.append(feat["cache"][rho][m])
                if use_ind and k > 0:
                    comps.append(feat["ind"][m])
                A = np.stack(comps, 1)
                w = em(A) if A.shape[1] > 1 and len(A) else np.ones(A.shape[1])
                weights[k] = w.tolist()
                total += -np.log2(A @ w).sum() if len(A) else 0.0
            score = total / feat["kn"].size
            if best is None or score < best["dev_bits"]:
                best = dict(eps=eps, rho=rho, weights=weights, dev_bits=float(score), use_cache=use_cache, use_ind=use_ind)
    return best


def apply(feat, par, n_omega):
    a0 = (1 - par["eps"]) * feat["kn"] + par["eps"] / n_omega
    q = np.zeros_like(a0)
    for k in range(4):
        m = feat["klen"] == k
        comps = [a0[m]]
        if par["use_cache"]:
            comps.append(feat["cache"][par["rho"]][m])
        if par["use_ind"] and k > 0:
            comps.append(feat["ind"][m])
        q[m] = np.stack(comps, 1) @ np.array(par["weights"][k])
    return -np.log2(q).reshape(-1)


def features(mem, stream):
    W = windows(stream)
    cache, ind, klen = cache_induction(W)
    return dict(kn=kn_target_probs(mem, W), cache=cache, ind=ind, klen=klen)


def main(script):
    D = DIRS[script]
    EVID.mkdir(parents=True, exist_ok=True)
    out = EVID / f"{script}.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    train, dev, test = (np.load(D / f"{k}.npy") for k in ("train", "dev", "test"))
    counts = np.load(D / "counts.npy")
    art = np.load(D / "test_article.npy")[1:]
    n_omega = len(counts)
    c0, t0 = time.process_time(), time.time()
    mem = RunMemory.build([train.astype(np.int64) + 2], n_omega + 2).modified_kn(prune_orders=())
    build_cpu, build_wall = time.process_time() - c0, time.time() - t0
    c0 = time.process_time()
    fdev = features(mem, dev)
    systems = dict(full=fit(fdev, n_omega), cache_only=fit(fdev, n_omega, use_ind=False),
                   induction_only=fit(fdev, n_omega, use_cache=False),
                   kn_alone=fit(fdev, n_omega, use_cache=False, use_ind=False))
    fit_cpu = time.process_time() - c0
    c0 = time.process_time()
    ftest = features(mem, test)
    bits = {name: apply(ftest, par, n_omega) for name, par in systems.items()}
    infer_cpu = time.process_time() - c0
    y = test[1:][: bits["full"].size]
    art = art[: len(y)]
    cnt = counts[y]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    klen = ftest["klen"].reshape(-1)
    res = dict(
        protocol="references/counts_cache_induction_protocol.md", script=script, targets=int(len(y)), omega=n_omega,
        systems=systems,
        bits={name: {b: (float(v[m].mean()) if m.any() else None) for b, m in masks.items()} for name, v in bits.items()},
        paired_vs_kn={name: {b: boot(bits[name] - bits["kn_alone"], art, m) for b, m in masks.items()}
                      for name in ("full", "cache_only", "induction_only")},
        match_length_share={str(k): float((klen == k).mean()) for k in range(4)},
        bits_by_match_length={str(k): dict(full=float(bits["full"][klen == k].mean()), kn_alone=float(bits["kn_alone"][klen == k].mean()))
                              for k in range(4) if (klen == k).any()},
        cpu_seconds=dict(memory_build=round(build_cpu, 2), weight_fit_on_dev=round(fit_cpu, 2),
                         total=round(build_cpu + fit_cpu, 2), test_inference=round(infer_cpu, 2)),
        memory_build_wall_seconds=round(build_wall, 2), memory_bytes=mem.model_nbytes(),
    )
    res["decision_exact_identity_pays"] = bool(res["paired_vs_kn"]["full"]["all"]["hi"] < 0)
    np.savez_compressed(EVID / f"{script}_targets.npz", full=bits["full"].astype(np.float32), kn_alone=bits["kn_alone"].astype(np.float32),
                        klen=klen)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("paired_vs_kn",)}, indent=1))
    for name, v in res["paired_vs_kn"].items():
        print(name, " ".join(f"{b}: {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]" for b, s in v.items() if s))


if __name__ == "__main__":
    main(sys.argv[1])
