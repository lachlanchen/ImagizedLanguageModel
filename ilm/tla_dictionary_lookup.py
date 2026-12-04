"""Lossless threshold lookup over native Egyptian dictionary spellings."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from operator import index

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein


def drops(word):
    """Distinct sequences obtained by removing one sign, in position order."""
    for i, sign in enumerate(word):
        if not i or sign != word[i - 1]:
            yield word[:i] + word[i + 1 :]


@dataclass(frozen=True, slots=True)
class Decision:
    minimum: int | None
    tied_forms: tuple[int, ...]
    route: str
    distance_evaluations: int


class DictionaryLookup:
    """Indices in results always refer to the caller's original form order."""

    def __init__(self, surface_forms, *, encodings=None):
        if encodings is None:
            self.sign_ids = {}
            self.words = [
                tuple(self.sign_ids.setdefault(s, len(self.sign_ids)) for s in form)
                for form in surface_forms
            ]
        else:
            self.sign_ids, self.words = encodings
        self.exact = defaultdict(list)
        self.deleted = defaultdict(list)
        postings = defaultdict(list)
        for i, word in enumerate(self.words):
            self.exact[word].append(i)
            for signature in drops(word):
                self.deleted[signature].append(i)
            for sign, count in Counter(word).items():
                postings[sign].append((i, count))
        self.postings = {}
        for sign, entries in postings.items():
            indices, counts = zip(*entries)
            self.postings[sign] = (
                np.asarray(indices, dtype=np.intp),
                np.asarray(counts, dtype=np.int32),
            )
        self.lengths = np.array([len(w) for w in self.words], dtype=np.int32)
        self.max_length = int(self.lengths.max(initial=0))

    @classmethod
    def from_reader(cls, reader):
        """Share the exhaustive reader's immutable sign IDs and encoded forms."""
        return cls(reader.surface_forms, encodings=(reader.signs, reader.sequences))

    def query(self, keys, train_distance):
        threshold = index(train_distance)
        if threshold < 0:
            raise ValueError("FIT distance must be nonnegative")
        if not threshold or not self.words:
            return Decision(None, (), "no_improvement_possible", 0)
        # Query-only symbols never equal a dictionary sign. They may share this
        # code because Levenshtein compares query positions only to bank ones.
        q = tuple(self.sign_ids.get(s, -1) for s in keys)
        identical = self.exact.get(q)
        if identical:
            return Decision(0, tuple(identical), "identical", 0)
        radius = threshold - 1
        if radius == 0:
            return Decision(None, (), "identity_absent", 0)
        if radius == 1:
            candidates = set(self.deleted.get(q, ()))
            for signature in drops(q):
                candidates.update(self.exact.get(signature, ()))
                candidates.update(self.deleted.get(signature, ()))
            ids = sorted(candidates)
            route = "one_deletion_signatures"
        else:
            shared = np.zeros(len(self.words), dtype=np.int32)
            for sign, count in Counter(q).items():
                if sign in self.postings:
                    indices, amounts = self.postings[sign]
                    shared[indices] += np.minimum(amounts, count)
            # The directional multiset deficit dominates the length difference.
            # This includes zero-overlap forms when the permitted radius is large.
            ids = np.flatnonzero(
                np.maximum(self.lengths, len(q)) - shared <= radius
            ).tolist()
            route = "sign_multiplicities"
        if not ids:
            return Decision(None, (), route, 0)
        distances = process.cdist(
            [q],
            [self.words[i] for i in ids],
            scorer=Levenshtein.distance,
            score_cutoff=min(radius, max(len(q), self.max_length)),
            dtype=np.int32,
            workers=1,
        )[0]
        minimum = int(distances.min())
        if minimum >= threshold:
            return Decision(None, (), route, len(ids))
        ties = tuple(ids[i] for i in np.flatnonzero(distances == minimum))
        return Decision(minimum, ties, route, len(ids))

    def lookup(self, keys, train_distance):
        """Replacement for DictionaryReader.lookup on the same surface inventory."""
        result = self.query(keys, train_distance)
        return result.minimum, result.tied_forms


def unanimous_lemma(tied_indices, form_lemmas):
    """Keep every raw lemma on every tied form; unknown-to-FIT IDs are eligible."""
    found = set()
    for i in tied_indices:
        found.update(form_lemmas[i])
    return next(iter(found)) if len(found) == 1 else None
