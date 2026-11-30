"""The suffix-array memory agrees with counting by brute force."""

import numpy as np

from ilm.suffix_memory import SuffixMemory, suffix_array


def test_suffix_array_orders_suffixes():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 4, 300)
    sa = suffix_array(t, depth=512)
    s = [tuple(t[i:]) for i in sa]
    assert s == sorted(s)


def test_counts_match_brute_force():
    rng = np.random.default_rng(1)
    text = rng.integers(0, 5, 4000)
    mem = SuffixMemory(text, depth=16)
    Q, K = 300, 10
    ctx = rng.integers(0, 5, (Q, K))
    ctx[rng.random((Q, K)) < 0.05] = -1
    y = rng.integers(0, 5, Q)
    length, count, follow = mem.longest(ctx, y)
    for q in range(Q):
        best, c_best, f_best = 0, 0, 0
        for k in range(1, K + 1):
            if (ctx[q, :k] < 0).any():
                break
            pat = ctx[q, :k][::-1]  # oldest first
            occ = [i for i in range(len(text) - k + 1) if (text[i : i + k] == pat).all()]
            if not occ:
                break
            best, c_best = k, len(occ)
            f_best = sum(1 for i in occ if i + k < len(text) and text[i + k] == y[q])
        assert (length[q], count[q]) == (best, c_best)
        # an occurrence at the very end of the text has no follower; the memory counts followers only
        assert follow[q] == f_best
