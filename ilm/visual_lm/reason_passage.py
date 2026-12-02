"""Learned boundaries of a supporting passage on an aligned pictured dictionary page."""

from functools import lru_cache
from hashlib import blake2b
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from .natural_reason import CELL, read_runs


@lru_cache(maxsize=12000)
def ink_id(b):
    return blake2b(b, digest_size=8).hexdigest()


def boundary_features(words, heading):
    names = [ink_id(w) for w in words]
    edges = [(ink_id(w[: CELL**2]), ink_id(w[-(CELL**2) :])) for w in words]
    heads = set(map(ink_id, heading))
    n = len(words)
    for i in range(n):
        features = [f"pos={int(10*i/n)}", f"length={min(n//10,8)}"]
        for j in range(max(0, i - 4), min(n, i + 5)):
            offset = j - i
            first, last = edges[j]
            features.extend(
                (f"w{offset}={names[j]}", f"i{offset}={first}", f"f{offset}={last}")
            )
            if names[j] in heads:
                features.append(f"heading{offset}")
        for j in range(max(0, i - 32), min(n, i + 33)):
            d = j - i
            region = (abs(d) // 8, d > 0)
            features.append(f"context{region}={names[j]}")
        features.extend((f"start={min(4,i)}", f"end={min(4,n-1-i)}"))
        yield features


def matrix(rows):
    return FeatureHasher(
        n_features=65536, input_type="string", alternate_sign=True
    ).transform(rows)


def best_interval(first, last):
    """Maximize the sum of two log odds over all ordered nonempty intervals."""
    best_start, start, end, value = 0, 0, 0, -np.inf
    for j, end_score in enumerate(last):
        if first[j] > first[best_start]:
            best_start = j
        score = first[best_start] + end_score
        if score > value:
            start, end, value = best_start, j, score
    return start, end


class PassageReader:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as f:
            self.coef = f["coef"]
            self.bias = f["bias"]
            self.question = str(f["question"])
        if self.coef.shape != (2, 65536) or self.bias.shape != (2,):
            raise ValueError("Unexpected passage model dimensions")

    def answer(self, page, question):
        rows = read_runs(page)
        q = [w for line in read_runs(question) for w in line]
        if ink_id(b"".join(q)) != self.question:
            raise ValueError(
                "This passage model was trained for the single explanation question"
            )
        words = [w for line in rows[1:] for w in line]
        if not words or not rows[0]:
            raise ValueError(
                "Expected headword followed by a nonempty source paragraph"
            )
        score = matrix(boundary_features(words, rows[0])) @ self.coef.T + self.bias
        start, end = best_interval(score[:, 0], score[:, 1])
        return words[start : end + 1], (start, end)
