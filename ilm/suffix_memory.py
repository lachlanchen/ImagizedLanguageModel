"""Exact-match memory of a text at every context length, as one suffix array.

For a context c_1 .. c_k (oldest first) and a next symbol y, the memory returns
how often the context occurred in the text and how often y followed it, for
every k at once. The suffix array is taken over the reversed text, so that a
longer context is a longer prefix and narrowing to it is one binary search.
Cost: about 12 bytes per symbol of text; no gradient step.
"""

import numpy as np


def suffix_array(text, depth=32):
    """Order of the suffixes of `text` by their first `depth` symbols (prefix doubling)."""
    n = len(text)
    rank = text.astype(np.int64) + 1  # 0 stands for "past the end"
    k = 1
    while True:
        nxt = np.zeros(n, np.int64)
        nxt[:-k] = rank[k:]
        key = rank * (int(rank.max()) + 2) + nxt
        del nxt
        order = np.argsort(key, kind="stable")
        sk = key[order]
        del key
        new = np.empty(n, np.int64)
        new[order] = np.cumsum(np.r_[True, sk[1:] != sk[:-1]])
        del sk, order
        rank = new
        k *= 2
        if k >= depth or int(rank.max()) == n:
            break
    return np.argsort(rank, kind="stable").astype(np.int32)


class SuffixMemory:
    def __init__(self, text, depth=32):
        self.n = len(text)
        self.R = np.ascontiguousarray(np.asarray(text)[::-1]).astype(np.int32)
        self.sa = suffix_array(self.R, depth)
        self.depth = depth

    def nbytes(self):
        return self.R.nbytes + self.sa.nbytes

    def _bound(self, lo, hi, d, target):
        """First index m in [lo, hi) whose suffix has a symbol >= target at offset d."""
        a, b = lo.copy(), hi.copy()
        while True:
            act = a < b
            if not act.any():
                return a
            mid = (a + b) // 2
            pos = self.sa[np.where(act, mid, 0)].astype(np.int64) + d
            val = np.where(pos < self.n, self.R[np.minimum(pos, self.n - 1)], -1)
            go = act & (val < target)
            a = np.where(go, mid + 1, a)
            b = np.where(act & ~go, mid, b)

    def _narrow(self, lo, hi, d, sym):
        """[lo, hi) restricted to suffixes with symbol `sym` at offset d (sym < 0 empties it)."""
        ok = (sym >= 0) & (hi > lo)
        s = np.where(ok, sym, 0)
        left, right = self._bound(lo, hi, d, s), self._bound(lo, hi, d, s + 1)
        return np.where(ok, left, lo), np.where(ok, right, lo)

    def longest(self, contexts, targets, min_len=1):
        """contexts: (Q, K) symbols, nearest first (column 0 is the symbol just before
        the target), -1 where there is none. Returns for each query the length of the
        longest context that occurs in the text (0 if shorter than min_len), how often
        it occurred, and how often `targets` followed it."""
        Q, K = contexts.shape
        K = min(K, self.depth - 1)
        lo, hi = np.zeros(Q, np.int64), np.full(Q, self.n, np.int64)
        best_len, best_count = np.zeros(Q, np.int64), np.zeros(Q, np.int64)
        for t in range(K):
            lo, hi = self._narrow(lo, hi, t, contexts[:, t].astype(np.int64))
            size = hi - lo
            got = size > 0
            best_len[got], best_count[got] = t + 1, size[got]
            if not got.any():
                break
        lo, hi = self._narrow(np.zeros(Q, np.int64), np.full(Q, self.n, np.int64), 0, targets.astype(np.int64))
        follow = np.zeros(Q, np.int64)
        for t in range(1, K + 1):
            need = best_len >= t
            if not need.any():
                break
            lo, hi = self._narrow(lo, hi, t, np.where(need, contexts[:, t - 1], -1).astype(np.int64))
            done = best_len == t
            follow[done] = (hi - lo)[done]
        short = best_len < min_len
        best_len[short], best_count[short], follow[short] = 0, 0, 0
        return best_len, best_count, follow
