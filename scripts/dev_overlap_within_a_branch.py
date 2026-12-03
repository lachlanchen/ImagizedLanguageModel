"""Development, not a registered test: what joining two experts question by question loses against joining them sign by sign.

The learner predicts a sign as a path of yes-or-no questions and joins its views at each question in the exponent.
Take two experts that each give a distribution over the next sign: a local one p (what followed the last two signs)
and a topical one q (what the signs 2 to 32 back make likely). Their product sign by sign is r(y) ~ p(y) q(y). At a
fork with branches L and R the product's answer is

    r(L) : r(R)  =  p(L) q(L) <p_L, q_L>  :  p(R) q(R) <p_R, q_R>,        <p_L, q_L> = sum over y in L of p(y | L) q(y | L)

(IlmTheory/Overlap.lean), so joining the two answers at the fork gives the product exactly when the experts overlap as
much inside one branch as inside the other, and otherwise it cannot see whether their mass inside a branch falls on
the same signs. This script measures what that costs on MiniMind's token stream with two simple counted experts, on
three trees over the signs (the learner's tree by likeness, Huffman's tree, a balanced tree of random halves), and how
much of it comes back when the product is formed sign by sign over the local expert's first K candidates only and
given to the fork-wise join as one more view.

Experts, both counted on the first 2^24 tokens: p, an interpolated count of what followed the last two signs, the last
sign, nothing (Witten and Bell's shares); q(y) ~ p0(y) exp(c0 s(y)), where s(y) sums, over the signs 2 to 32 back in
the passage, the logarithm of how much more often y stood within 32 after that sign than anywhere. Every weight (the
exponents, the temper c0, weights by depth) is fitted on 6,144 positions after the counted text and scored on 6,144
others; nothing here touches the learner.

    python3 -W ignore scripts/dev_overlap_within_a_branch.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402

OUT = ROOT / "references/evidence/overlap_within_a_branch/result.json"
N_TRAIN, WINDOW, N_FIT, N_TEST = 1 << 24, 32, 6144, 6144
TEMPERS = (0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24)
EPS = 1e-12


@njit(cache=True)
def window_counts(T, n, end, W):
    C = np.zeros((n, n), np.int32)
    for t in range(1, len(T)):
        y = T[t]
        for d in range(1, W + 1):
            if t - d < 0:
                break
            x = T[t - d]
            if x == end:  # the passage began after this sign
                break
            if d > 1:
                C[x, y] += 1
    return C


def ranges(tree, n):
    """Leaves in the order of the tree, and for every sign and depth the stretch of leaves under its fork and under the branch it takes."""
    node, bit, length = tree["node"], tree["bit"], tree["length"]
    D = int(length.max())
    order = sorted(range(n), key=lambda s: tuple(int(b) for b in bit[s, : length[s]]))
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    lo, hi = np.zeros((n, D + 1), np.int64), np.zeros((n, D + 1), np.int64)
    for d in range(D):
        m = length > d
        j = node[m, d]
        a, b = np.full(n, n, np.int64), np.full(n, -1, np.int64)
        np.minimum.at(a, j, pos[m])
        np.maximum.at(b, j, pos[m])
        lo[m, d], hi[m, d] = a[j], b[j] + 1
    for s in range(n):  # past its last fork a sign is a leaf
        lo[s, length[s] :], hi[s, length[s] :] = pos[s], pos[s] + 1
    for s in range(0, n, 97):
        for d in range(length[s]):
            assert lo[s, d] <= lo[s, d + 1] and hi[s, d + 1] <= hi[s, d] and hi[s, d] - lo[s, d] > hi[s, d + 1] - lo[s, d + 1]
    return np.asarray(order), lo, hi, length.astype(np.int64), D


def fork_logits(P, y, order, lo, hi, length, D):
    """For each position and depth: the logit of the branch the true sign takes, under the distribution P (positions x signs). Depths past the path are 0."""
    c = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P[:, order], axis=1)], axis=1)
    r = np.arange(len(P))[:, None]
    d = np.arange(D)[None, :]
    whole = c[r, hi[y][:, :D]] - c[r, lo[y][:, :D]]
    part = c[r, hi[y][:, 1 : D + 1]] - c[r, lo[y][:, 1 : D + 1]]
    f = np.clip(part / np.maximum(whole, 1e-300), 1e-9, 1 - 1e-9)
    z = np.log(f) - np.log1p(-f)
    return np.where(d < length[y][:, None], z, 0.0)


def join_loss(w, Z, per_depth, D):
    """Bits per sign of the fork-wise join: at each fork the true branch has probability sigmoid(sum_i w_i z_i)."""
    k = len(Z)
    W = w.reshape(k, D) if per_depth else np.repeat(w.reshape(k, 1), D, axis=1)
    u = sum(W[i][None, :] * Z[i] for i in range(k))
    live = Z[0] != 0
    return float((np.logaddexp(0.0, -u) * live).sum(1).mean() / np.log(2))


def fit_join(Zfit, Ztest, D, per_depth=False):
    k = len(Zfit)
    w0 = np.ones(k * (D if per_depth else 1))
    w0[len(w0) // k :] = 0.5
    got = minimize(join_loss, w0, args=(Zfit, per_depth, D), method="L-BFGS-B", options=dict(maxiter=400))
    return join_loss(got.x, Ztest, per_depth, D), got.x


def main():
    t0 = time.process_time()
    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    n, end = info["signs"], info["line_end_token"]
    stream = np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")
    T = np.asarray(stream[:N_TRAIN], np.int64)
    first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
    counts = np.bincount(first, minlength=n)
    vectors = mixer.neighbour_vectors(first, n)
    trees = dict(likeness=mixer.tree_by_likeness(counts, vectors), frequency=mixer.tree_by_frequency(counts),
                 random_halves=mixer.tree_by_likeness(counts, np.random.default_rng(0).standard_normal((n, 16))))
    # the local expert's counts
    uni = np.bincount(T, minlength=n).astype(np.float64)
    p0 = (uni + 0.5) / (uni.sum() + 0.5 * n)
    C2 = np.bincount(T[:-1] * n + T[1:], minlength=n * n).reshape(n, n).astype(np.float64)
    c1, t1 = C2.sum(1), (C2 > 0).sum(1).astype(np.float64)
    keys, k3 = np.unique((T[:-2] * n + T[1:-1]) * n + T[2:], return_counts=True)
    ctx = keys // n
    t2 = np.bincount(ctx, minlength=n * n).astype(np.float64)
    c2 = np.bincount(ctx, weights=k3, minlength=n * n)
    # the topical expert's counts
    Wc = window_counts(T, n, end, WINDOW).astype(np.float64)
    wx = Wc.sum(1)
    R = (np.log((Wc + 64.0 * p0[None, :]) / (wx[:, None] + 64.0)) - np.log(p0)[None, :]).astype(np.float32)
    del Wc
    print("counted", round(time.process_time() - t0), flush=True)

    rng = np.random.default_rng(1)
    after = np.asarray(stream[N_TRAIN - 64 : N_TRAIN + (1 << 21)], np.int64)
    at = np.sort(rng.choice(np.arange(64, len(after)), N_FIT + N_TEST, replace=False))
    rng.shuffle(at)
    y = after[at]
    LP = np.zeros((len(at), n), np.float32)  # log p, the local expert
    S = np.zeros((len(at), n), np.float32)  # the topical score
    for i, t in enumerate(at):
        x1, x2 = after[t - 1], after[t - 2]
        p2 = (C2[x1] + t1[x1] * p0) / (c1[x1] + t1[x1]) if c1[x1] > 0 else p0
        g = x2 * n + x1
        if c2[g] > 0:
            a, b = np.searchsorted(keys, [g * n, (g + 1) * n])
            row = np.zeros(n)
            row[keys[a:b] - g * n] = k3[a:b]
            p3 = (row + t2[g] * p2) / (c2[g] + t2[g])
        else:
            p3 = p2
        LP[i] = np.log(p3)
        for d in range(1, WINDOW + 1):
            x = after[t - d]
            if x == end:
                break
            if d > 1:
                S[i] += R[x]
    lp0 = np.log(p0).astype(np.float32)
    F, G = slice(0, N_FIT), slice(N_FIT, N_FIT + N_TEST)
    rows = np.arange(len(at))
    bits = lambda logp, part: float(-(logp[rows[part], y[part]]).mean() / np.log(2))
    res = dict(what="Development: two counted experts over MiniMind's token stream joined sign by sign and fork by fork; bits per token on %d positions, every weight fitted on %d others" % (N_TEST, N_FIT),
               counted_tokens=N_TRAIN, window=WINDOW, local=bits(LP, G), unigram=float(-(lp0[y[G]]).mean() / np.log(2)))
    print("experts built", round(time.process_time() - t0), "local", round(res["local"], 4), flush=True)

    def product(w, part):  # the product sign by sign, exponents w
        u = w[0] * LP[part] + w[1] * S[part]
        return u - logsumexp(u, axis=1, keepdims=True)

    got = minimize(lambda w: float(-(product(w, F)[np.arange(N_FIT), y[F]]).mean() / np.log(2)), np.array([1.0, 0.08]), method="Nelder-Mead",
                   options=dict(xatol=1e-3, fatol=1e-4, maxiter=80))
    wp = got.x
    PR = product(wp, G)
    res["product_sign_by_sign"] = dict(bits=float(-(PR[np.arange(N_TEST), y[G]]).mean() / np.log(2)), exponents=[float(v) for v in wp])
    # the topical expert alone and the mixture of the two, best temper on the fit positions
    best = None
    for c0 in TEMPERS:
        q = lp0[None, :] + c0 * S
        q -= logsumexp(q, axis=1, keepdims=True)
        fitb = bits(q, F)
        if best is None or fitb < best[0]:
            best = (fitb, c0, bits(q, G))
    res["topical"] = dict(bits=best[2], temper=best[1])
    q = lp0[None, :] + best[1] * S
    q -= logsumexp(q, axis=1, keepdims=True)
    mix = lambda lam, part: float(-np.log2(lam * np.exp(LP[rows[part], y[part]].astype(np.float64)) + (1 - lam) * np.exp(q[rows[part], y[part]].astype(np.float64))).mean())
    lam = min(np.linspace(0.5, 0.99, 50), key=lambda v: mix(v, F))
    res["mixture"] = dict(bits=mix(lam, G), share_of_local=float(lam))
    print(json.dumps({k: res[k] for k in ("local", "topical", "mixture", "product_sign_by_sign")}), flush=True)

    # the product over the local expert's first K candidates only, the rest left as the local expert has them
    cand = {}
    P_loc = np.exp(LP.astype(np.float64))
    top = np.argsort(-LP, axis=1)[:, :64]
    for K in (4, 16, 64):
        idx = top[:, :K]
        r = np.arange(len(at))[:, None]

        def cand_dist(c, K=K, idx=idx, r=r):
            w = P_loc[r, idx] * np.exp(c * S[r, idx].astype(np.float64))
            w *= (P_loc[r, idx].sum(1) / w.sum(1))[:, None]
            out = P_loc.copy()
            out[r, idx] = w
            return out

        c = min(TEMPERS + (0.32, 0.4), key=lambda v: float(-np.log2(cand_dist(v)[rows[F], y[F]]).mean()))
        PK = cand_dist(c)
        cand[K] = PK if K == 16 else None
        res[f"product_over_first_{K}"] = dict(bits=float(-np.log2(PK[rows[G], y[G]]).mean()), temper=float(c),
                                               true_sign_among_them=float((idx[G] == y[G][:, None]).any(1).mean()))
        print(K, json.dumps(res[f"product_over_first_{K}"]), flush=True)

    # fork by fork, on three trees
    res["trees"] = {}
    for name, tree in trees.items():
        order, lo, hi, length, D = ranges(tree, n)
        Zl = fork_logits(P_loc, y, order, lo, hi, length, D)
        check = float((np.logaddexp(0.0, -Zl[G]) * (Zl[G] != 0)).sum(1).mean() / np.log(2))
        ZK = fork_logits(cand[16], y, order, lo, hi, length, D)
        row = dict(mean_depth_of_the_true_sign=float(length[y[G]].mean()), local_through_the_forks=check)
        bestj = None
        for c0 in TEMPERS:
            q = lp0[None, :].astype(np.float64) + c0 * S.astype(np.float64)
            q = np.exp(q - logsumexp(q, axis=1, keepdims=True))
            Zt = fork_logits(q, y, order, lo, hi, length, D)
            fitb, w = fit_join([Zl[F], Zt[F]], [Zl[F], Zt[F]], D)
            if bestj is None or fitb < bestj[0]:
                bestj = (fitb, c0, Zt, w)
        _, c0, Zt, w = bestj
        row["join_fork_by_fork"] = dict(bits=join_loss(w, [Zl[G], Zt[G]], False, D), temper=c0, weights=[float(v) for v in w])
        row["join_fork_by_fork_weights_by_depth"] = dict(bits=fit_join([Zl[F], Zt[F]], [Zl[G], Zt[G]], D, per_depth=True)[0])
        b3, w3 = fit_join([Zl[F], Zt[F], ZK[F]], [Zl[G], Zt[G], ZK[G]], D)
        row["join_with_the_product_over_first_16_as_a_view"] = dict(bits=b3, weights=[float(v) for v in w3])
        row["lost_to_the_forks"] = row["join_fork_by_fork"]["bits"] - res["product_sign_by_sign"]["bits"]
        row["share_of_the_product's_gain_kept"] = (res["local"] - row["join_fork_by_fork"]["bits"]) / (res["local"] - res["product_sign_by_sign"]["bits"])
        res["trees"][name] = row
        print(name, json.dumps(row), flush=True)
    res["cpu_seconds"] = round(time.process_time() - t0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
