"""E14: the vectorised page cache and exact-match induction equal a brute-force
reading of their definitions, and the fitted mixture is a distribution."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402


def brute(w, j, rho, alphabet):
    hist = w[:j]
    wts = np.array([rho ** (j - 1 - i) for i in range(j)])
    cache = np.array([wts[hist == a].sum() for a in range(alphabet)]) / wts.sum()
    ind, klen = np.zeros(alphabet), 0
    for k in (3, 2, 1):
        if j < k + 1:
            continue
        conts = [w[i] for i in range(k, j) if (w[i - k : i] == w[j - k : j]).all()]
        if conts:
            ind = np.bincount(conts, minlength=alphabet) / len(conts)
            klen = k
            break
    return cache, ind, klen


def test_cache_and_induction_match_brute_force():
    rng = np.random.default_rng(0)
    alphabet = 5
    W = rng.integers(0, alphabet, size=(40, e14.CTX + 1))
    cache, ind, klen = e14.cache_induction(W)
    for n in range(len(W)):
        for j in range(1, e14.CTX + 1):
            y = W[n, j]
            for rho in (1.0, 0.9):
                c, i, k = brute(W[n], j, rho, alphabet)
                assert abs(cache[rho][n, j - 1] - c[y]) < 1e-12
                assert abs(c.sum() - 1) < 1e-12
            assert klen[n, j - 1] == k
            assert abs(ind[n, j - 1] - i[y]) < 1e-12
            assert k == 0 or abs(i.sum() - 1) < 1e-12


def test_em_weights_are_a_distribution_and_do_not_lose_to_a_component():
    rng = np.random.default_rng(1)
    A = rng.random((500, 3)) + 1e-3
    w = e14.em(A)
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all()
    fitted = -np.log(A @ w).mean()
    for i in range(3):
        assert fitted <= -np.log(A[:, i]).mean() + 1e-9  # no worse than any single component
