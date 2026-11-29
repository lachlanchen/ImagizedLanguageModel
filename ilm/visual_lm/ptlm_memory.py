"""Units, visual-run memory and spelling route for the page-tilted writer (PTLM v1).

* `scan_text` turns clean text into the runs and separator marks that the
  deployed `Print.scan` reads from the rendered page (letters are exact cell
  addresses; the separator is the smallest non-zero mark class in the gap).
* `RunMemory` is an interpolated Kneser-Ney model over runs with contexts of up
  to three runs. It is the deployed lexical memory q0 of the theory: stored,
  consulted at inference and counted as storage.
* `SpellingRoute` is a letter 5-gram with an end symbol. It gives every string
  positive probability, restoring support (`tilt_support`, `mixture_novel_bound`).
"""

import math
import re
from collections import defaultdict

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"  # passage_selector.ALPHABET
MAX_RUN = 23
PAD, BOS = 0, 1
FIRST_ID = 2
SHIFT = 21  # bits per run id inside packed context keys (ids < 2**21)
MASK21 = (1 << SHIFT) - 1
MARKS = {**{c: 1 for c in ".!?"}, **{c: 2 for c in "\"'"}, ";": 3, ",": 4, ":": 5, "-": 6}
_RUN = re.compile(r"[A-Za-z]+")


def gap_mark(gap):
    """Mark class of the cells between two runs, exactly as `Print.scan`."""
    best = 0
    for ch in gap:
        if ch.isspace():
            continue
        m = MARKS.get(ch, 7)
        if best == 0 or m < best:
            best = m
    return best


def scan_text(text):
    """Runs and the separator mark after each run."""
    found = list(_RUN.finditer(text))
    runs = [m.group() for m in found]
    marks = []
    for i, m in enumerate(found):
        stop = found[i + 1].start() if i + 1 < len(found) else len(text)
        marks.append(gap_mark(text[m.end() : stop]))
    return runs, marks


class Vocab:
    """Run strings <-> integer ids. Ids 0 and 1 are padding and book start."""

    def __init__(self, words=()):
        self.words = ["<pad>", "<s>"]
        self.index = {}
        for w in words:
            self.add(w)

    def add(self, w):
        i = self.index.get(w)
        if i is None:
            i = len(self.words)
            if i >= 1 << SHIFT:
                raise ValueError("vocabulary exceeds packed key range")
            self.index[w] = i
            self.words.append(w)
        return i

    def encode(self, runs):
        return np.fromiter((self.add(w) for w in runs), dtype=np.int32, count=len(runs))

    def __len__(self):
        return len(self.words)

    def letter_table(self):
        """(V, 23) letter addresses 1..52 (0 pad) and lengths, for the pixel run encoder."""
        table = np.zeros((len(self.words), MAX_RUN), np.int8)
        lengths = np.zeros(len(self.words), np.int8)
        pos = {c: i + 1 for i, c in enumerate(LETTERS)}
        for i, w in enumerate(self.words[FIRST_ID:], FIRST_ID):
            codes = [pos[c] for c in w[:MAX_RUN]]
            table[i, : len(codes)] = codes
            lengths[i] = len(codes)
        return table, lengths


def _pack(cols):
    key = np.zeros(len(cols[0]), np.int64)
    for c in cols:
        key = (key << SHIFT) | c.astype(np.int64)
    return key


def _unique_pairs(ctx, y, weight=None):
    """Sorted unique (ctx, y) pairs with summed counts."""
    order = np.lexsort((y, ctx))
    c, yy = ctx[order], y[order]
    new = np.empty(len(c), bool)
    new[0] = True
    new[1:] = (c[1:] != c[:-1]) | (yy[1:] != yy[:-1])
    idx = np.flatnonzero(new)
    if weight is None:
        counts = np.diff(np.append(idx, len(c))).astype(np.int32)
    else:
        counts = np.add.reduceat(weight[order], idx).astype(np.int32)
    return c[idx], yy[idx], counts


class _Table:
    """One order: unique contexts with totals and distinct-continuation counts,
    and (context rank, run) pairs with counts, plus a per-context count order."""

    def __init__(self, uctx, uy, counts):
        newctx = np.empty(len(uctx), bool)
        newctx[0] = True
        newctx[1:] = uctx[1:] != uctx[:-1]
        starts = np.flatnonzero(newctx)
        self.ctx = uctx[starts]
        self.total = np.add.reduceat(counts.astype(np.int64), starts).astype(np.int64)
        self.types = np.diff(np.append(starts, len(uctx))).astype(np.int32)
        rank = np.cumsum(newctx) - 1
        self.pair = (rank.astype(np.int64) << SHIFT) | uy.astype(np.int64)
        self.y = uy.astype(np.int32)
        self.count = counts
        self.by_count = np.lexsort((-counts, rank)).astype(np.int64)
        self.start = starts.astype(np.int64)

    FIELDS = ("ctx", "total", "types", "pair", "y", "count", "by_count", "start")

    def arrays(self, prefix):
        out = {f"{prefix}_{k}": getattr(self, k) for k in self.FIELDS}
        for extra in ("bo", "bom", "D"):
            if hasattr(self, extra):
                out[f"{prefix}_{extra}"] = getattr(self, extra)
        return out

    @classmethod
    def from_arrays(cls, d, prefix):
        t = cls.__new__(cls)
        for k in cls.FIELDS:
            setattr(t, k, d[f"{prefix}_{k}"])
        for extra in ("bo", "bom", "D"):
            if f"{prefix}_{extra}" in d:
                setattr(t, extra, d[f"{prefix}_{extra}"])
        return t

    def backoff_types(self):
        """Back-off weight numerator divided by the discount (types, or its pruned correction)."""
        return getattr(self, "bo", self.types)

    def pruned(self, discount, min_count=2):
        """Count cutoff with exact Kneser-Ney renormalisation (E6): drop pairs with
        count < min_count, keep each surviving context's total, and add the pruned
        discount mass (1 - d) * n_pruned to its back-off, so every context stays
        normalised. Contexts with no surviving pair back off with weight exactly 1
        and are removed. Index arrays are stored as int32."""
        rank = (self.pair >> SHIFT).astype(np.int64)
        keep = self.count >= min_count
        n_pruned = np.bincount(rank[~keep], minlength=len(self.ctx))
        kept_types = np.bincount(rank[keep], minlength=len(self.ctx))
        alive = kept_types > 0
        new_rank = np.cumsum(alive) - 1
        t = _Table.__new__(_Table)
        t.ctx = self.ctx[alive]
        t.total = self.total[alive].astype(np.int32)
        t.types = kept_types[alive].astype(np.int32)
        t.bo = (self.backoff_types()[alive] + (1 - discount) / discount * n_pruned[alive]).astype(np.float32)
        r = new_rank[rank[keep]]
        t.y = self.y[keep]
        t.count = self.count[keep]
        t.pair = (r.astype(np.int64) << SHIFT) | t.y.astype(np.int64)
        t.by_count = np.lexsort((-t.count, r)).astype(np.int32)
        t.start = np.concatenate([[0], np.cumsum(t.types)[:-1]]).astype(np.int32)
        return t

    def modified(self, D, prune):
        """E9: modified Kneser-Ney discounts D = (D1, D2, D3+) by count, with the E6
        cutoff when `prune`: a pruned singleton gives its whole count to the back-off.
        The back-off mass is the sum of what the context discounts, so every
        context stays normalised (`kn_normalised`)."""
        rank = (self.pair >> SHIFT).astype(np.int64)
        c = self.count.astype(np.float64)
        disc = np.where(c >= 3, D[2], np.where(c == 2, D[1], D[0]))
        keep = c >= 2 if prune else np.ones(len(c), bool)
        bom = np.bincount(rank, weights=np.where(keep, disc, c), minlength=len(self.ctx))
        kept_types = np.bincount(rank[keep], minlength=len(self.ctx))
        alive = kept_types > 0
        new_rank = np.cumsum(alive) - 1
        t = _Table.__new__(_Table)
        t.ctx = self.ctx[alive]
        t.total = self.total[alive].astype(np.int32)
        t.types = kept_types[alive].astype(np.int32)
        t.bom = bom[alive].astype(np.float64)
        t.D = np.asarray(D, np.float64)
        r = new_rank[rank[keep]]
        t.y = self.y[keep]
        t.count = self.count[keep]
        t.pair = (r.astype(np.int64) << SHIFT) | t.y.astype(np.int64)
        t.by_count = np.lexsort((-t.count, r)).astype(np.int32)
        t.start = np.concatenate([[0], np.cumsum(t.types)[:-1]]).astype(np.int32)
        return t

    def count_of_counts_discounts(self):
        """Chen-Goodman estimates of D1, D2, D3+ from this table's count-of-counts."""
        n = [int((self.count == r).sum()) for r in (1, 2, 3, 4)]
        if min(n) == 0:  # too few counts to estimate (tiny tables): plain discount
            return (0.75, 0.75, 0.75), n
        y = n[0] / (n[0] + 2 * n[1])
        return (1 - 2 * y * n[1] / n[0], 2 - 3 * y * n[2] / n[1], 3 - 4 * y * n[3] / n[2]), n

    def compact(self):
        """Same table with int32 index arrays."""
        t = _Table.__new__(_Table)
        for k in self.FIELDS:
            setattr(t, k, getattr(self, k))
        t.total, t.types = self.total.astype(np.int32), self.types.astype(np.int32)
        t.by_count, t.start = self.by_count.astype(np.int32), self.start.astype(np.int32)
        return t

    def find(self, key):
        r = np.searchsorted(self.ctx, key)
        r = np.minimum(r, len(self.ctx) - 1)
        return r, self.ctx[r] == key

    def pair_count(self, r, found, y):
        pk = (r.astype(np.int64) << SHIFT) | y.astype(np.int64)
        p = np.minimum(np.searchsorted(self.pair, pk), len(self.pair) - 1)
        hit = found & (self.pair[p] == pk)
        return np.where(hit, self.count[p], 0)


class RunMemory:
    """Interpolated Kneser-Ney over runs, order 4 (contexts of up to 3 runs)."""

    def __init__(self, discount=0.75):
        self.d = discount

    @classmethod
    def build(cls, books, vocab_size, discount=0.75):
        m = cls(discount)
        parts = [np.concatenate([np.full(3, BOS, np.int32), b.astype(np.int32)]) for b in books]
        s = np.concatenate(parts).astype(np.int64)
        target = np.ones(len(s), bool)
        offs = np.cumsum([0] + [len(p) for p in parts[:-1]])
        for o in offs:
            target[o : o + 3] = False
        i = np.flatnonzero(target)
        w0, w1, w2, y = s[i - 3], s[i - 2], s[i - 1], s[i]
        m.tokens = int(len(i))
        m.vocab_size = int(vocab_size)
        # raw order-4 counts
        u4c, u4y, c4 = _unique_pairs(_pack([w0, w1, w2]), y)
        m.t4 = _Table(u4c, u4y, c4)
        m.best4 = m._best(m.t4)
        # raw lower-order maxima for the count rule
        r3c, r3y, rc3 = _unique_pairs(_pack([w1, w2]), y)
        m.rule3 = m._best(_Table(r3c, r3y, rc3))
        del r3c, r3y, rc3
        r2c, r2y, rc2 = _unique_pairs(w2, y)
        m.rule2 = m._best(_Table(r2c, r2y, rc2))
        del r2c, r2y, rc2
        raw1 = np.bincount(y, minlength=vocab_size).astype(np.int64)
        m.unigram_raw = raw1
        # Kneser-Ney continuation counts for orders 3, 2, 1
        u3c, u3y, c3 = _unique_pairs(u4c & ((1 << (2 * SHIFT)) - 1), u4y)
        m.t3 = _Table(u3c, u3y, c3)
        u2c, u2y, c2 = _unique_pairs(u3c & MASK21, u3y)
        m.t2 = _Table(u2c, u2y, c2)
        cont1 = np.bincount(u2y, minlength=vocab_size).astype(np.int64)
        m.unigram = cont1 / cont1.sum()
        m.top_unigram = np.argsort(-raw1)[:32].astype(np.int32)
        return m

    @classmethod
    def build_chunked(cls, books, vocab_size, discount=0.75, chunk=120):
        """E10: identical counts to `build`, accumulated over book chunks to bound memory."""
        parts4, parts3, parts2 = [], [], []
        raw1 = np.zeros(vocab_size, np.int64)
        tokens = 0
        for k in range(0, len(books), chunk):
            sub = books[k : k + chunk]
            ps = [np.concatenate([np.full(3, BOS, np.int32), b.astype(np.int32)]) for b in sub]
            st = np.concatenate(ps).astype(np.int64)
            target = np.ones(len(st), bool)
            offs = np.cumsum([0] + [len(x) for x in ps[:-1]])
            for o in offs:
                target[o : o + 3] = False
            i = np.flatnonzero(target)
            w0, w1, w2, y = st[i - 3], st[i - 2], st[i - 1], st[i]
            tokens += len(i)
            raw1 += np.bincount(y, minlength=vocab_size)
            c, yy, n = _unique_pairs(_pack([w0, w1, w2]), y)
            parts4.append((c, yy.astype(np.int32), n))
            c, yy, n = _unique_pairs(_pack([w1, w2]), y)
            parts3.append((c, yy.astype(np.int32), n))
            c, yy, n = _unique_pairs(w2, y)
            parts2.append((c, yy.astype(np.int32), n))
            del st, target, i, w0, w1, w2, y

        def merge(parts):
            c = np.concatenate([x[0] for x in parts])
            yy = np.concatenate([x[1] for x in parts])
            n = np.concatenate([x[2] for x in parts]).astype(np.int64)
            parts.clear()
            return _unique_pairs(c, yy, weight=n)

        m = cls(discount)
        m.tokens, m.vocab_size = int(tokens), int(vocab_size)
        r3c, r3y, rc3 = merge(parts3)
        m.rule3 = m._best(_Table(r3c, r3y, rc3))
        del r3c, r3y, rc3
        r2c, r2y, rc2 = merge(parts2)
        m.rule2 = m._best(_Table(r2c, r2y, rc2))
        del r2c, r2y, rc2
        u4c, u4y, c4 = merge(parts4)
        m.t4 = _Table(u4c, u4y, c4)
        m.best4 = m._best(m.t4)
        m.unigram_raw = raw1
        u3c, u3y, c3 = _unique_pairs(u4c & ((1 << (2 * SHIFT)) - 1), u4y)
        del u4c, u4y, c4
        m.t3 = _Table(u3c, u3y, c3)
        u2c, u2y, c2 = _unique_pairs(u3c & MASK21, u3y)
        m.t2 = _Table(u2c, u2y, c2)
        cont1 = np.bincount(u2y, minlength=vocab_size).astype(np.int64)
        m.unigram = cont1 / cont1.sum()
        m.top_unigram = np.argsort(-raw1)[:32].astype(np.int32)
        return m

    @staticmethod
    def _best(t):
        """Per-context most frequent continuation and its count."""
        first = t.by_count[t.start]
        return dict(ctx=t.ctx, y=t.y[first], count=t.count[first])

    def save(self, path):
        d = dict(discount=np.array(self.d), tokens=np.array(self.tokens), vocab_size=np.array(self.vocab_size),
                 unigram=self.unigram, unigram_raw=self.unigram_raw, top_unigram=self.top_unigram)
        for name in ("t4", "t3", "t2"):
            d.update(getattr(self, name).arrays(name))
        for name in ("best4", "rule3", "rule2"):
            for k, v in getattr(self, name).items():
                d[f"{name}_{k}"] = v
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(float(d["discount"]))
        m.tokens, m.vocab_size = int(d["tokens"]), int(d["vocab_size"])
        m.unigram, m.unigram_raw, m.top_unigram = d["unigram"], d["unigram_raw"], d["top_unigram"]
        for name in ("t4", "t3", "t2"):
            setattr(m, name, _Table.from_arrays(d, name))
        for name in ("best4", "rule3", "rule2"):
            setattr(m, name, {k: d[f"{name}_{k}"] for k in ("ctx", "y", "count")})
        return m

    def _keys(self, ctx):
        ctx = ctx.astype(np.int64)
        return {4: _pack([ctx[:, 0], ctx[:, 1], ctx[:, 2]]), 3: _pack([ctx[:, 1], ctx[:, 2]]), 2: ctx[:, 2]}

    def prob(self, ctx, y):
        """q0(y | last three runs). ctx: (N, 3) ids, y: (N,) ids. Runs outside the memory get 0."""
        y = y.astype(np.int64)
        inside = y < len(self.unigram)
        p = np.where(inside, self.unigram[np.minimum(y, len(self.unigram) - 1)], 0.0)
        keys = self._keys(ctx)
        for order, t in ((2, self.t2), (3, self.t3), (4, self.t4)):
            r, found = t.find(keys[order])
            c = t.pair_count(r, found, np.where(inside, y, 0)) * inside
            tot = np.where(found, t.total[r], 1)
            if hasattr(t, "bom"):  # E9: modified discounts
                disc = np.where(c >= 3, t.D[2], np.where(c == 2, t.D[1], np.where(c == 1, t.D[0], 0.0)))
                interp = (np.maximum(c - disc, 0) + t.bom[r] * p) / tot
            else:
                interp = (np.maximum(c - self.d, 0) + self.d * t.backoff_types()[r] * p) / tot
            p = np.where(found, interp, p)
        return p

    def candidates(self, ctx, per_order=24):
        """Top continuations at orders 4, 3, 2 plus the 32 most frequent runs: (N, K) ids, -1 padded."""
        keys = self._keys(ctx)
        cols = []
        for order, t in ((4, self.t4), (3, self.t3), (2, self.t2)):
            r, found = t.find(keys[order])
            start = t.start[r]
            n = np.where(found, t.types[r], 0)
            j = start[:, None] + np.arange(per_order)[None]
            ok = np.arange(per_order)[None] < n[:, None]
            yy = t.y[t.by_count[np.minimum(j, len(t.by_count) - 1)]]
            cols.append(np.where(ok, yy, -1))
        cols.append(np.broadcast_to(self.top_unigram[None], (len(ctx), len(self.top_unigram))))
        return np.concatenate(cols, 1).astype(np.int32)

    def count_rule(self, ctx):
        """Earlier comparator: most frequent continuation of the longest suffix (3, 2, 1 runs)
        whose best continuation was seen at least three times; else the most frequent run."""
        keys = self._keys(ctx)
        out = np.full(len(ctx), int(self.top_unigram[0]), np.int64)
        done = np.zeros(len(ctx), bool)
        for order, best in ((4, self.best4), (3, self.rule3), (2, self.rule2)):
            r = np.minimum(np.searchsorted(best["ctx"], keys[order]), len(best["ctx"]) - 1)
            ok = (best["ctx"][r] == keys[order]) & (best["count"][r] >= 3) & ~done
            out[ok] = best["y"][r][ok]
            done |= ok
        return out

    def pruned(self, min_count=2, orders=(4, 3)):
        """E6: count cutoff at the given orders with exact renormalisation; the
        count-rule tables (baseline only) are carried over unchanged."""
        m = RunMemory(self.d)
        m.tokens, m.vocab_size = self.tokens, self.vocab_size
        m.unigram, m.unigram_raw, m.top_unigram = self.unigram, self.unigram_raw, self.top_unigram
        for o in (4, 3, 2):
            t = getattr(self, f"t{o}")
            setattr(m, f"t{o}", t.pruned(self.d, min_count) if o in orders else t.compact())
        m.best4, m.rule3, m.rule2 = self.best4, self.rule3, self.rule2
        return m

    def modified_kn(self, prune_orders=(4, 3)):
        """E9: modified Kneser-Ney discounts at every order, estimated from the full
        tables' count-of-counts, with the E6 cutoff at `prune_orders`."""
        m = RunMemory(self.d)
        m.tokens, m.vocab_size = self.tokens, self.vocab_size
        m.unigram, m.unigram_raw, m.top_unigram = self.unigram, self.unigram_raw, self.top_unigram
        m.discounts = {}
        for o in (4, 3, 2):
            t = getattr(self, f"t{o}")
            D, n = t.count_of_counts_discounts()
            m.discounts[o] = dict(D=list(D), count_of_counts=n)
            setattr(m, f"t{o}", t.modified(D, prune=o in prune_orders))
        m.best4, m.rule3, m.rule2 = self.best4, self.rule3, self.rule2
        return m

    def model_nbytes(self):
        """Bytes the model uses (orders 4, 3, 2 and the unigram); excludes count-rule tables."""
        n = self.unigram.nbytes + self.top_unigram.nbytes
        for t in (self.t4, self.t3, self.t2):
            n += sum(v.nbytes for v in t.arrays("x").values())
        return int(n)

    def nbytes(self):
        n = self.unigram.nbytes + self.unigram_raw.nbytes
        for t in (self.t4, self.t3, self.t2):
            n += sum(getattr(t, k).nbytes for k in ("ctx", "total", "types", "pair", "y", "count", "by_count", "start"))
        for b in (self.best4, self.rule3, self.rule2):
            n += sum(v.nbytes for v in b.values())
        return int(n)


class SpellingRoute:
    """Interpolated absolute-discount letter 5-gram with an end symbol; positive on every string."""

    END = "$"

    def __init__(self, order=5, discount=0.75):
        self.order, self.d = order, discount
        self.symbols = LETTERS + self.END
        self.counts = [defaultdict(lambda: np.zeros(len(self.symbols))) for _ in range(order)]

    def fit(self, words, weights):
        sym = {c: i for i, c in enumerate(self.symbols)}
        for w, n in zip(words, weights):
            if not w:
                continue
            s = "^" * (self.order - 1) + w + self.END
            for i in range(self.order - 1, len(s)):
                for k in range(self.order):
                    self.counts[k][s[i - k : i]][sym[s[i]]] += n
        self.tables = []
        for k in range(self.order):
            tab = {}
            for h, v in self.counts[k].items():
                tot = v.sum()
                tab[h] = (np.maximum(v - self.d, 0) / tot, self.d * (v > 0).sum() / tot)
            self.tables.append(tab)
        del self.counts
        return self

    def logprob(self, w):
        sym = {c: i for i, c in enumerate(self.symbols)}
        s = "^" * (self.order - 1) + w + self.END
        total = 0.0
        for i in range(self.order - 1, len(s)):
            c = sym.get(s[i])
            if c is None:
                return -math.inf
            p = 1.0 / len(self.symbols)
            for k in range(self.order):
                entry = self.tables[k].get(s[i - k : i])
                if entry is not None:
                    p = entry[0][c] + entry[1] * p
            total += math.log(p)
        return total
