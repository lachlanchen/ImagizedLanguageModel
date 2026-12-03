"""Learn correspondence between a pictured commentary and the clauses of its entry."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BINS = 8192
WIDTH = 48


@lru_cache(maxsize=131072)
def bucket(piece):
    # Keys are fixed-width digests of actual ink. Keep unigrams and pairs distinct.
    raw = b"".join(bytes.fromhex(key) for key in piece)
    h = int.from_bytes(sha256(bytes([len(piece)]) + raw).digest()[:4], "big")
    return h % BINS, 1 if h & BINS else -1


@dataclass
class Run:
    indices: np.ndarray
    weights: np.ndarray
    singles: dict
    pairs: dict


def unit_counts(counts):
    scale = sqrt(sum(c * c for c in counts.values()))
    return {k: c / scale for k, c in counts.items()} if scale else {}


def encode(keys):
    if not keys:
        raise ValueError("Expected a nonempty sequence of pictured glyphs")
    singles = Counter(keys)
    pairs = Counter(zip(keys, keys[1:]))
    hashed = Counter()
    for key, n in singles.items():
        index, sign = bucket((key,))
        hashed[index] += sign * n
    for pair, n in pairs.items():
        index, sign = bucket(pair)
        hashed[index] += sign * n
    hashed = unit_counts(hashed)
    return Run(
        np.fromiter(hashed, dtype=np.int64),
        np.fromiter(hashed.values(), dtype=np.float32),
        unit_counts(singles),
        unit_counts(pairs),
    )


def dot(left, right):
    if len(left) > len(right):
        left, right = right, left
    return sum(v * right.get(k, 0.0) for k, v in left.items())


def overlap(query, clause):
    return dot(query.singles, clause.singles), dot(query.pairs, clause.pairs)


@dataclass
class NoteExample:
    query: Run
    clauses: tuple
    overlap: np.ndarray

    @classmethod
    def prepare(cls, query, clauses):
        if len(clauses) < 2:
            raise ValueError("Each entry must offer at least two distinct clauses")
        return cls(
            query,
            clauses,
            np.array([overlap(query, c) for c in clauses], dtype=np.float32),
        )


def project(embedding, runs):
    lengths = [len(r.indices) for r in runs]
    offsets = np.cumsum([0, *lengths[:-1]], dtype=np.int64)
    ids = np.concatenate([r.indices for r in runs])
    weights = np.concatenate([r.weights for r in runs])
    return embedding(
        torch.from_numpy(ids),
        torch.from_numpy(offsets),
        per_sample_weights=torch.from_numpy(weights),
    )


class DuanReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.notes = nn.EmbeddingBag(BINS, WIDTH, mode="sum")
        self.clauses = nn.EmbeddingBag(BINS, WIDTH, mode="sum")
        nn.init.normal_(self.notes.weight, std=0.1)
        nn.init.normal_(self.clauses.weight, std=0.1)
        self.lexical = nn.Parameter(torch.full((2,), 0.5))

    def forward(self, examples):
        lengths = [len(e.clauses) for e in examples]
        q = project(self.notes, [e.query for e in examples])
        c = project(self.clauses, [clause for e in examples for clause in e.clauses])
        owners = torch.repeat_interleave(
            torch.arange(len(examples)), torch.tensor(lengths)
        )
        sim = torch.from_numpy(np.concatenate([e.overlap for e in examples]))
        scores = (q[owners] * c).sum(dim=1) + sim @ self.lexical
        return nn.utils.rnn.pad_sequence(
            scores.split(lengths), batch_first=True, padding_value=-torch.inf
        )

    def loss(self, examples, target):
        return F.cross_entropy(
            self(examples), torch.as_tensor(target, dtype=torch.long)
        )

    @torch.inference_mode()
    def choose(self, example, arm="learned"):
        if arm == "first":
            return 0
        if arm == "lexical":
            return int(example.overlap.mean(axis=1).argmax())
        if arm != "learned":
            raise ValueError(f"Unknown commentary reader {arm}")
        return int(self([example])[0].argmax())
