"""Training-translation retrieval and open glyph decoding from a predicted visual sentence vector."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

from ilm.visual_lm.usage_planner import features
from ilm.visual_lm.usage_writer import ESCAPE


def top_indices(values, count):
    """Decreasing score, first fit occurrence on ties."""
    return np.argsort(-values, kind="stable")[:count]


def normalized(values):
    x = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Invalid semantic vector")
    return x / norm


class TranslationMemory:
    def __init__(self, surfaces, vectors):
        self.tiles = surfaces["tiles"]
        if len(self.tiles) != len(set(self.tiles)):
            raise ValueError("Repeated optical tile")
        self.targets = [
            tuple(self.tiles[i] for i in seq) for seq in surfaces["targets"]
        ]
        self.target_ids = surfaces["target_ids"]
        self.rows = surfaces["rows"]
        if len(self.targets) != len(vectors) or len(self.target_ids) != len(vectors):
            raise ValueError("Mismatched translation memory")
        self.vectors = normalized(vectors)
        self._lexical_matrix = None

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        with gzip.open(directory / "surfaces.json.gz", "rt") as f:
            surfaces = json.load(f)
        vectors = np.load(
            directory / "vectors.f16.npy", mmap_mode="r", allow_pickle=False
        )
        return cls(surfaces, vectors)

    def neighbours(self, vector):
        scores = self.vectors @ normalized(vector)
        ids = top_indices(scores, 8)
        logits = scores[ids].astype(np.float64) / 0.05
        weights = np.exp(logits - logits[0])
        weights /= weights.sum()
        return ids.tolist(), weights.tolist(), scores[ids].tolist()

    def lexical(self, source):
        if self._lexical_matrix is None:
            self.vectorizer = DictVectorizer()
            counts = self.vectorizer.fit_transform(
                features((), tuple(self.tiles[i] for i in source_ids))
                for _, source_ids, _ in self.rows
            )
            self.transform = TfidfTransformer(sublinear_tf=True)
            self._lexical_matrix = self.transform.fit_transform(counts).tocsr()
        query = self.transform.transform(
            self.vectorizer.transform([features((), source)])
        )
        scores = (self._lexical_matrix @ query.T).toarray()[:, 0]
        i = int(scores.argmax())
        return self.rows[i][0], self.rows[i][2], float(scores[i])


class Continuations:
    """Each sentence supplies at most its original weight at every prefix."""

    def __init__(self, sequences, weights):
        if (
            len(sequences) != len(weights)
            or not sequences
            or not np.isclose(sum(weights), 1)
        ):
            raise ValueError("Expected normalized weights for the retrieved sentences")
        self.votes = defaultdict(Counter)
        for seq, weight in zip(sequences, weights, strict=True):
            if not seq or not np.isfinite(weight) or weight < 0:
                raise ValueError("Invalid retrieved sentence")
            self.votes[()][seq[0]] += weight
            positions = defaultdict(Counter)
            for i in range(1, len(seq) + 1):
                following = seq[i] if i < len(seq) else None
                for width in range(1, min(8, i) + 1):
                    positions[seq[i - width : i]][following] += 1
            for context, counts in positions.items():
                denom = sum(counts.values())
                for tile, count in counts.items():
                    self.votes[context][tile] += weight * count / denom

    def after(self, prefix):
        if not prefix:
            return 0, self.votes[()]
        for width in range(min(8, len(prefix)), 0, -1):
            context = tuple(prefix[-width:])
            if context in self.votes:
                return width, self.votes[context]
        return 0, {}


def hybrid(runtime, state, memory, *, cap=192):
    ids, weights, cosines = memory.neighbours(state.vector)
    votes = Continuations([memory.targets[i] for i in ids], weights)
    label_index = {tile: i for i, tile in enumerate(runtime.labels)}
    if len(label_index) != len(runtime.labels) or runtime.labels[0] is not None:
        raise ValueError("Unexpected decoder label order")
    prefix, widths = [], []
    for _ in range(cap + 1):
        width, evidence = votes.after(prefix)
        logits = np.asarray(runtime.next_logits(state, tuple(prefix)), dtype=np.float64)
        if logits.shape != (len(label_index),) or not np.isfinite(logits).all():
            raise ValueError("Invalid next-glyph scores")
        p = np.exp(logits - logits.max())
        scores = 0.25 * (1 - ESCAPE) * p / p.sum()
        for tile, value in evidence.items():
            scores[label_index[tile]] += value
        best = runtime.labels[int(scores.argmax())]
        widths.append(width if evidence else -1)
        if best is None:
            stop = "eos"
            break
        if len(prefix) == cap:
            stop = "cap"
            break
        prefix.append(best)
    return (
        tuple(prefix),
        stop,
        dict(
            neighbours=[memory.target_ids[i] for i in ids],
            similarities=cosines,
            weights=weights,
            suffix_lengths=widths,
        ),
    )
