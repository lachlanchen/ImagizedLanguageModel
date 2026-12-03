"""Sparse bilingual lexical alignment on native ink keys. No text decoder is used."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path
import pickle
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix

WHITE = sha256(bytes(1024)).hexdigest()
BACKGROUND = 0.2
PSEUDOCOUNT = 2.0
UPDATES = 5


@lru_cache(maxsize=16384)
def ink(key):
    if not isinstance(key, str) or len(key) != 64:
        raise ValueError("Expected the SHA-256 hex digest of a native tile")
    raw = bytes.fromhex(key)
    if raw.hex() != key:
        raise ValueError("Use canonical lowercase hex for native tiles")
    return raw


def features(keys, chinese):
    """No Unicode or inferred punctuation classes; only blank pixels delimit runs."""
    counts = Counter()
    run = []

    def end():
        if run and not chinese:
            counts[b"W" + sha256(b"".join(run)).digest()] += 1
            if len(run) >= 4:
                for marker, part in ((b"P", run[:3]), (b"S", run[-3:])):
                    counts[marker + sha256(b"".join(part)).digest()] += 0.25
        run.clear()

    for key in keys:
        blob = ink(key)
        if key == WHITE:
            end()
        else:
            if chinese:
                counts[b"C" + blob] += 1
                if run:
                    counts[b"B" + sha256(run[-1] + blob).digest()] += 0.5
            run.append(blob)
    end()
    return counts


@dataclass
class Vector:
    ids: np.ndarray
    counts: np.ndarray
    mix: np.ndarray


class Vocabulary:
    def __init__(self, df, freq, n):
        keep = sorted(k for k in df if k[:1] in (b"C", b"W") or df[k] >= 2)
        if not keep:
            raise ValueError("Empty training vocabulary")
        self.index = {k: i for i, k in enumerate(keep)}
        prior = np.array([freq[k] + 0.1 for k in keep], dtype=np.float64)
        self.background = prior / prior.sum()
        self.idf = np.minimum(
            6, 1 + np.log((n + 1) / np.array([df[k] + 1 for k in keep] + [1]))
        )

    def encode(self, counts):
        mass = Counter()
        unknown = len(self.index)
        for key, count in counts.items():
            i = self.index.get(key, unknown)
            if i != unknown or key[:1] in (b"C", b"W"):
                mass[i] += count
        ids = np.fromiter(mass, dtype=np.int32, count=len(mass))
        vals = np.fromiter(mass.values(), dtype=np.float64, count=len(mass))
        weighted = vals * self.idf[ids]
        return Vector(ids, vals, weighted / weighted.sum() if len(ids) else weighted)


def pattern(documents, size):
    offsets = np.cumsum([0] + [len(d.ids) for d in documents], dtype=np.int64)
    indices = np.concatenate([d.ids for d in documents])
    return csr_matrix(
        (np.ones(len(indices), dtype=bool), indices, offsets),
        shape=(len(documents), size),
    )


class Alignment:
    """Conditional rows are sparse observed mass plus a multiple of the marginal."""

    def __init__(self, excess, backoff):
        self.excess = excess
        self.backoff = backoff

    @classmethod
    def fit(cls, xs, ys, source, target):
        n = len(target.index)
        topology = (pattern(xs, len(source.index)).T @ pattern(ys, n)).tocsr()
        topology.sort_indices()
        ptr = topology.indptr
        cols = topology.indices
        rows = np.repeat(np.arange(len(source.index), dtype=np.int32), np.diff(ptr))
        codes = rows.astype(np.int64) * n + cols
        back = np.ones(len(source.index))
        mass = np.zeros(len(cols), dtype=float)
        footprint = 4 * sum(
            len(x.ids) * len(y.ids) for x, y in zip(xs, ys, strict=True)
        )

        def positions(x, y):
            keys = x.ids.astype(np.int64)[:, None] * n + y.ids[None, :]
            return np.searchsorted(codes, keys).astype(np.int32)

        # Above this limit recompute positions; both paths use the same counts.
        cache = (
            [positions(x, y) for x, y in zip(xs, ys, strict=True)]
            if footprint <= 128 * 1024**2
            else None
        )
        for _ in range(UPDATES):
            counts = np.zeros_like(mass)
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                pos = cache[i] if cache is not None else positions(x, y)
                bg = target.background[y.ids]
                component = (
                    (1 - BACKGROUND)
                    * x.mix[:, None]
                    * (mass[pos] + back[x.ids, None] * bg)
                )
                pred = BACKGROUND * bg + component.sum(axis=0)
                # Within this document the feature ids are distinct on both sides.
                counts[pos] += component * (y.counts / pred)
            den = (
                np.bincount(rows, weights=counts, minlength=len(source.index))
                + PSEUDOCOUNT
            )
            mass = counts / den[rows]
            back = PSEUDOCOUNT / den
        table = csr_matrix((mass, cols, ptr), shape=topology.shape)
        return cls(table, back)

    def predict(self, x, target):
        valid = x.ids < len(self.backoff)
        ids = x.ids[valid]
        w = x.mix[valid]
        if not ids.size:
            return target.background.copy()
        marginal = BACKGROUND + (1 - BACKGROUND) * (
            x.mix[~valid].sum() + w @ self.backoff[ids]
        )
        return marginal * target.background + (1 - BACKGROUND) * (
            self.excess[ids].T @ w
        )

    def propagate(self, dist, target):
        marginal = BACKGROUND + (1 - BACKGROUND) * (dist @ self.backoff)
        return marginal * target.background + (1 - BACKGROUND) * (self.excess.T @ dist)


def lift(distribution, doc, vocab):
    use = doc.ids < len(vocab.index)
    ids = doc.ids[use]
    return float(doc.mix[use] @ np.log(distribution[ids] / vocab.background[ids]))


class Baseline:
    schema = 1

    def __init__(self, chinese, english, tables):
        self.chinese = chinese
        self.english = english
        self.tables = tables

    @classmethod
    def fit(cls, train_rows):
        # Intern repeated features while ingesting; each distinct definition or
        # translation surface has only one stored feature bag.
        start = monotonic()
        docs = {}
        bags = []
        df = [Counter(), Counter()]
        freq = [Counter(), Counter()]
        ids = set()

        def doc(keys, is_chinese):
            ident = (is_chinese, tuple(keys))
            cached = docs.get(ident)
            if cached is None:
                cached = features(ident[1], is_chinese)
                if not cached:
                    raise ValueError("Empty training strip")
                docs[ident] = cached
            return cached

        for r in train_rows:
            if r["id"] in ids:
                raise ValueError("Duplicate training link")
            ids.add(r["id"])
            x, g = doc(r["example"], True), doc(r["gloss"], False)
            t = doc(r["translation"], False) if r["translation"] is not None else None
            df[0].update(x.keys())
            df[1].update(g.keys() | t.keys() if t is not None else g.keys())
            freq[0].update(x)
            freq[1].update(g)
            if t is not None:
                freq[1].update(t)
            bags.append((x, g, t))
        n = len(bags)
        z, e = [Vocabulary(d, f, n) for d, f in zip(df, freq, strict=True)]
        encoded = {
            id(b): (z if chinese else e).encode(b) for (chinese, _), b in docs.items()
        }
        data = [
            tuple(encoded[id(b)] if b is not None else None for b in row)
            for row in bags
        ]
        docs.clear()
        del bags, df, freq, encoded, ids
        encoded_at = monotonic()
        complete = [r for r in data if r[2] is not None]
        tables = {}
        for family, rows, a, b, v, w in (
            ("direct", data, 0, 1, z, e),
            ("translation", complete, 0, 2, z, e),
            ("pivot", complete, 2, 1, e, e),
        ):
            if rows:
                x = [r[a] for r in rows]
                y = [r[b] for r in rows]
                tables[family] = (Alignment.fit(x, y, v, w), Alignment.fit(y, x, w, v))
        return cls(z, e, tables), dict(
            rows=n,
            with_translation=len(complete),
            source_and_encoding_seconds=encoded_at - start,
            alignment_seconds=monotonic() - encoded_at,
            chinese_features=len(z.index),
            english_features=len(e.index),
            table_entries={k: [x.excess.nnz for x in v] for k, v in tables.items()},
        )

    def scores(self, chinese_keys, candidate_keys):
        z, e = self.chinese, self.english
        x = z.encode(features(chinese_keys, True))
        fwd, rev = self.tables["direct"]
        direct = fwd.predict(x, e)
        translation = self.tables.get("translation")
        if translation:
            zt, tz = translation
            tg, gt = self.tables["pivot"]
            translated = zt.predict(x, e)
            pivot = tg.propagate(translated, e)
        scores = []
        for keys in candidate_keys:
            y = e.encode(features(keys, False))
            s = (lift(direct, y, e) + lift(rev.predict(y, z), x, z)) / 2
            if translation:
                same = (lift(translated, y, e) + lift(tz.predict(y, z), x, z)) / 2
                back = tz.propagate(gt.predict(y, e), z)
                via = (lift(pivot, y, e) + lift(back, x, z)) / 2
                s = 0.5 * s + 0.25 * (same + via)
            if not math.isfinite(s):
                raise ValueError("Nonfinite lexical score")
            scores.append(s)
        return scores

    def choose(self, chinese_keys, candidate_keys):
        scores = self.scores(chinese_keys, candidate_keys)
        if not scores:
            raise ValueError("At least one pictured candidate is required")
        return max(range(len(scores)), key=scores.__getitem__)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as f:
            model = pickle.load(f)
        if type(model) is not cls or model.schema != 1:
            raise ValueError("Unexpected trusted lexical checkpoint")
        return model
