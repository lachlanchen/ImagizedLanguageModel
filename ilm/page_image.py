"""The page as one image (experiment E34): a 64x64 picture of what a page is about,
matched against a picture kept for every character, and used to tilt the count
memory's prediction. Counting only.

For anchors h (the most frequent characters) and candidates c, T[h, c] is the log of
how much more often c follows h at a distance of 4 to 64 characters than c occurs
at all. A page's image is the histogram of its anchors beyond the nearest three;
the fit of c is the mean of T[h, c] over them; the count memory's probability of c
is multiplied by exp(lam * fit) and renormalised (`log_pool_optimal` in the Lean files).
"""

import numpy as np

from ilm.visual_lm.ptlm_memory import BOS
from ilm.visual_lm.zh_hybrid import dense_kn

NEAR, KAPPA, LAMBDAS = 4, 300.0, (0.5, 1.0, 2.0, 4.0)


def topic_table(W, n_vocab, anchors=4096, kappa=KAPPA):
    """W: (windows, 1 + T) symbols. Returns the anchors and T (anchors x anchors, float32)."""
    span = W.shape[1] - 1
    tc = np.bincount(W[:, 1:].reshape(-1), minlength=n_vocab).astype(np.float64)
    a = min(anchors, n_vocab)
    anchor = np.argsort(-tc, kind="stable")[:a]
    aidx = -np.ones(n_vocab, np.int64)
    aidx[anchor] = np.arange(a)
    Wa = aidx[W]
    N, nh = np.zeros(a * a, np.int64), np.zeros(a, np.int64)
    for d in range(NEAR, span + 1):
        h, c = Wa[:, : span + 1 - d].reshape(-1), Wa[:, d:].reshape(-1)
        ok = h >= 0
        nh += np.bincount(h[ok], minlength=a)
        ok &= c >= 0
        N += np.bincount(h[ok] * a + c[ok], minlength=a * a)
    pa = (tc / tc.sum())[anchor]
    safe = np.maximum(pa, 1e-300)[None, :]
    T = np.log((N.reshape(a, a) + kappa * safe) / ((nh[:, None] + kappa) * safe))
    return anchor, np.where(pa[None, :] > 0, T, 0.0).astype(np.float32)


def tilted(mem, W, n_vocab, anchor, T, lams, chunk=256):
    """For every target of the windows W: the count memory's probability, and for each
    lam its probability after the page-image tilt. Returns (kn, {lam: tilted})."""
    n, span = W.shape[0], W.shape[1] - 1
    aidx = -np.ones(n_vocab, np.int64)
    aidx[anchor] = np.arange(len(anchor))
    kn = np.zeros((n, span))
    out = {lam: np.zeros((n, span)) for lam in lams}
    for a in range(0, n, chunk):
        Wc = W[a : a + chunk]
        m = len(Wc)
        S, Wa, rows = Wc + 2, aidx[Wc], np.arange(m)
        H, cnt = np.zeros((m, len(anchor)), np.float32), np.zeros(m)
        for j in range(1, span + 1):
            if j >= NEAR:
                h = Wa[:, j - NEAR]
                ok = h >= 0
                H[ok] += T[h[ok]]
                cnt += ok
            ctx = np.stack([S[:, j - k] if j - k >= 0 else np.full(m, BOS) for k in (3, 2, 1)], 1)
            P = dense_kn(mem, ctx, n_vocab)
            y, ya = Wc[:, j], Wa[:, j]
            py = P[rows, y].astype(np.float64)
            kn[a : a + m, j - 1] = py
            Pa = P[:, anchor].astype(np.float64)
            s = (H / np.maximum(cnt, 1)[:, None]).astype(np.float64)
            sy = np.where(ya >= 0, s[rows, np.maximum(ya, 0)], 0.0)
            for lam in lams:
                out[lam][a : a + m, j - 1] = py * np.exp(lam * sy) / (1.0 + (Pa * np.expm1(lam * s)).sum(1))
    return kn, out


def tilt_one(B, far, anchor, aidx, T, lam):
    """B: the count memory's distribution over all characters (modified in place and
    returned, still summing to what it summed to); far: the page's characters beyond
    the nearest three."""
    h = aidx[np.asarray(far, np.int64)]
    h = h[h >= 0]
    if not len(h):
        return B
    s = T[h].astype(np.float64).mean(0)
    total = B.sum()
    B[anchor] *= np.exp(lam * s)
    return B * (total / B.sum())
