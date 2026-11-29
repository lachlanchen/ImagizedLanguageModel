"""E15 (references/ilm_u_protocol.md): the exact E14 count system as a dense base
over the whole event space, for a multiplicative neural correction.

`CountBase.dense(W)` returns, for every target position of a batch of
65-symbol windows, the full E14 mixture
    b = (1 - gamma_k - eta_k) ((1 - eps) q_KN + eps / |Omega|) + gamma_k cache + eta_k induction
as an array (windows * 64, |Omega|). Gathering it at the targets reproduces
E14's own target probabilities (unit test and a check on the real test set).
"""

import numpy as np

from ilm.visual_lm.ptlm_memory import BOS

CTX = 64


def dense_kn(mem, ctx, n_omega):
    """Modified Kneser-Ney distributions over Omega for contexts `ctx` (N, 3), ids shifted by 2."""
    P = np.tile(mem.unigram[2 : 2 + n_omega].astype(np.float32), (len(ctx), 1))
    keys = mem._keys(ctx)
    for order, t in ((2, mem.t2), (3, mem.t3), (4, mem.t4)):
        r, found = t.find(keys[order])
        rows = np.flatnonzero(found)
        if not len(rows):
            continue
        rr = r[rows]
        tot = t.total[rr].astype(np.float64)
        P[rows] *= (t.bom[rr] / tot)[:, None].astype(np.float32)
        n = t.types[rr].astype(np.int64)
        st = t.start[rr].astype(np.int64)
        first = np.cumsum(n) - n
        offs = np.arange(int(n.sum())) - np.repeat(first, n) + np.repeat(st, n)
        c = t.count[offs].astype(np.float64)
        disc = np.where(c >= 3, t.D[2], np.where(c == 2, t.D[1], t.D[0]))
        vals = np.maximum(c - disc, 0) / np.repeat(tot, n)
        yy = t.y[offs].astype(np.int64) - 2
        ok = yy >= 0
        P[np.repeat(rows, n)[ok], yy[ok]] += vals[ok].astype(np.float32)
    return P


class CountBase:
    def __init__(self, mem, n_omega, par):
        self.mem, self.n, self.eps, self.rho = mem, n_omega, par["eps"], par["rho"]
        self.w = {int(k): np.asarray(v, np.float64) for k, v in par["weights"].items()}  # [kn, cache, (induction)]

    def dense(self, W):
        """W: (n, 65) symbol ids. Returns (n * 64, |Omega|) float32 probabilities, rows ordered window by window."""
        n = len(W)
        S = W + 2
        ctx = np.stack([np.stack([S[:, j - k] if j - k >= 0 else np.full(n, BOS) for k in (3, 2, 1)], 1)
                        for j in range(1, CTX + 1)], 1).reshape(-1, 3)
        B = dense_kn(self.mem, ctx, self.n)
        B *= np.float32(1 - self.eps)
        B += np.float32(self.eps / self.n)
        w0 = np.zeros(n * CTX)
        rows_c, cols_c, vals_c = [], [], []
        for j in range(1, CTX + 1):
            pos = np.arange(n) * CTX + (j - 1)
            # exact-match induction: longest k in (3, 2, 1) with an earlier occurrence
            k = np.zeros(n, np.int64)
            M = np.zeros((n, max(j - 1, 0)), bool)  # column i - 1 <-> continuation position i
            if j >= 2:
                m1 = W[:, 0 : j - 1] == W[:, j - 1 : j]
                M, k = m1.copy(), (m1.sum(1) > 0).astype(np.int64)
                if j >= 3:
                    m2 = m1[:, 1:] & (W[:, 0 : j - 2] == W[:, j - 2 : j - 1])
                    has = m2.sum(1) > 0
                    M[has] = np.concatenate([np.zeros((n, 1), bool), m2], 1)[has]
                    k[has] = 2
                    if j >= 4:
                        m3 = m2[:, 1:] & (W[:, 0 : j - 3] == W[:, j - 3 : j - 2])
                        has = m3.sum(1) > 0
                        M[has] = np.concatenate([np.zeros((n, 2), bool), m3], 1)[has]
                        k[has] = 3
            wk = np.stack([np.pad(self.w[int(x)], (0, 3 - len(self.w[int(x)]))) for x in k])  # (n, 3): kn, cache, induction
            w0[pos] = wk[:, 0]
            # page cache over the j earlier symbols, recency-weighted
            wts = self.rho ** (j - 1 - np.arange(j)).astype(np.float64)
            wts /= wts.sum()
            rows_c.append(np.repeat(pos, j))
            cols_c.append(W[:, :j].reshape(-1))
            vals_c.append((wk[:, 1:2] * wts[None]).reshape(-1))
            if j >= 2:
                cnt = M.sum(1)
                a, i = np.nonzero(M)
                rows_c.append(pos[a])
                cols_c.append(W[a, i + 1])
                vals_c.append(wk[a, 2] / cnt[a])
        B *= w0[:, None].astype(np.float32)
        np.add.at(B, (np.concatenate(rows_c), np.concatenate(cols_c)), np.concatenate(vals_c).astype(np.float32))
        return B
