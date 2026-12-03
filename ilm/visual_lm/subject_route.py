"""Estimate a shared-subject route and its two roles from aligned native ink."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from .event_arguments import (
    _Lexicon, _Optics, _THREADS, _categories, _ink, _pool, _position, _rates,
)


_SEED = 20261203
_RATES = 12
_INTERVAL = [0, 2, 3, 5, 6, 8]
_GATE_OFFSETS = np.arange(-3, 3)
_PAIR_OFFSETS = np.arange(-2, 3)
_GATE_NUMERIC = 3 + 6 * _RATES + 4 + 1 + _RATES + 2 * len(_INTERVAL)
_PAIR_NUMERIC = 8 + 10 * _RATES + 3 * len(_INTERVAL)
_GATE_CATEGORIES = range(_GATE_NUMERIC, _GATE_NUMERIC + 9)
_PAIR_CATEGORIES = range(_PAIR_NUMERIC, _PAIR_NUMERIC + 12)


@dataclass
class _Event:
    words: np.ndarray | range
    child: int
    donor: int
    donor_role: int | None
    child_role: int | None
    fold: int

    @property
    def routed(self):
        return self.donor < len(self.words)


def _page_fold(keys):
    return sha256(b"".join(key[0] for key in keys)).digest()[0] % 4


def _read(rows, geometry):
    lexicon = _Lexicon({}, {}, {})
    endings, last_cells, events = [], [], []
    for words, child, donor, donor_role, child_role in rows:
        keys = _ink(words)
        n = len(keys)
        child = _position(child, n - 1)
        donor = _position(donor, n)
        if donor == child:
            raise ValueError("A subject donor must differ from the marked child")
        roles = [None if role is None else _position(role, 1) for role in (donor_role, child_role)]
        if geometry:
            ids, fold = range(n), 0
        else:
            ids = lexicon.encode(keys, endings, last_cells)
            fold = _page_fold(keys)
        events.append(_Event(ids, child, donor, *roles, fold))
    if not events:
        raise ValueError("Expected at least one training event")
    return events, lexicon, np.asarray(endings, np.intp), np.asarray(last_cells, np.intp)


def _counts(events, vocabulary_size):
    counts = np.zeros((4, vocabulary_size, 1 + _RATES), np.int32)
    for event in events:
        words, p, d = event.words, event.child, event.donor
        table = counts[event.fold]
        np.add.at(table[:, 0], words, 1)
        table[words[p], 1] += 1
        if not event.routed:
            if p:
                table[words[p - 1], 6] += 1
            np.add.at(table[:, 7], words[max(0, p - 3):p], 1)
            continue
        table[words[p], 2] += 1
        table[words[d], 3] += 1
        if p:
            table[words[p - 1], 4] += 1
        lo, hi = sorted((p, d))
        np.add.at(table[:, 5], words[lo + 1:hi], 1)
        if d:
            table[words[d - 1], 8] += 1
        np.add.at(table[:, 9], words[max(0, d - 3):d], 1)
        for endpoint, role in ((d, event.donor_role), (p, event.child_role)):
            if role == 1:
                table[words[endpoint], 10] += 1
            if role is not None and endpoint:
                table[words[endpoint - 1], 11 if role == 1 else 12] += 1
    return counts


def _fit_optics(events, lexicon, endings, last_cells):
    counts = _counts(events, len(lexicon.whole))
    totals = counts.sum(axis=0)
    word_ids = _categories(totals[:, 0], lexicon.whole)
    pooled = _pool(totals[:, :1], endings, len(lexicon.ending))
    ending_ids = _categories(pooled[:, 0], lexicon.ending)
    tables = tuple(
        _Optics(lexicon, _rates(totals - fold, endings, last_cells, lexicon), word_ids, ending_ids)
        for fold in counts
    )
    return tables, np.column_stack((word_ids, ending_ids[endings]))


@dataclass
class _Page:
    rates: np.ndarray
    categories: np.ndarray
    interval: np.ndarray

    @classmethod
    def build(cls, rates, categories):
        # The final row denotes a missing optical position.
        rates = np.vstack((rates, np.zeros((1, _RATES), np.float32)))
        categories = np.vstack((categories, np.ones((1, 2), np.uint8)))
        return cls(rates, categories, rates[:, _INTERVAL])

    def local(self, centres, offsets):
        n = len(self.rates) - 1
        shifted = centres[:, None] + offsets
        shifted = np.where((shifted >= 0) & (shifted < n), shifted, n)
        rates = self.rates[shifted].reshape(len(centres), -1)
        identities = np.column_stack((self.categories[shifted, 0], self.categories[centres, 1]))
        return rates, identities


def _gate_features(n, p, page):
    geometry = np.asarray([n, p, n - 1 - p], np.float32)
    if page is None:
        return geometry
    rates, identities = page.local(np.array([p]), _GATE_OFFSETS)
    sides = [side.max(axis=0, initial=0)[[0, 2]] for side in
             (page.rates[:p], page.rates[p + 1:n])]
    cue, distance = n, 0
    if p:
        prefix = page.rates[max(0, p - 12):p][::-1]
        distance = 1 + int(np.argmax(prefix[:, 3] / (prefix[:, 3] + prefix[:, 5] + .001)))
        cue = p - distance
    after_cue = cue + 1 if cue + 1 < p else n
    between = page.interval[cue + 1:p]
    return np.concatenate((
        geometry, rates[0], *sides, [distance], page.rates[cue],
        between.sum(axis=0), between.max(axis=0, initial=0),
        identities[0], page.categories[[cue, after_cue], 0],
    )).astype(np.float32, copy=False)


def _between(values, anchor, endpoints):
    # Accumulate towards each page edge and shift by one to exclude the endpoint.
    sums = np.zeros_like(values)
    maxima = np.zeros_like(values)
    for side in (np.arange(anchor - 1, -1, -1), np.arange(anchor + 1, len(values))):
        interior = values[side[:-1]]
        sums[side[1:]] = interior.cumsum(axis=0)
        maxima[side[1:]] = np.maximum.accumulate(interior, axis=0)
    return sums[endpoints], maxima[endpoints]


def _pair_features(n, anchor, endpoints, page):
    delta = endpoints - anchor
    geometry = np.column_stack((
        np.full_like(endpoints, n), np.full_like(endpoints, anchor), endpoints,
        np.full_like(endpoints, n - 1 - anchor), n - 1 - endpoints,
        delta, np.abs(delta), np.sign(delta),
    )).astype(np.float32)
    if page is None:
        return geometry
    origin, origin_ids = page.local(np.array([anchor]), _PAIR_OFFSETS)
    target, target_ids = page.local(endpoints, _PAIR_OFFSETS)
    sums, maxima = _between(page.interval[:n], anchor, endpoints)
    left = endpoints[:, None] + np.arange(-4, 0)
    left_max = page.interval[np.where(left >= 0, left, n)].max(axis=1)
    return np.column_stack((
        geometry, np.broadcast_to(origin, (len(delta), origin.shape[1])),
        target, sums, maxima, left_max,
        np.broadcast_to(origin_ids, (len(delta), origin_ids.shape[1])), target_ids,
    ))


def _sample(event, rng):
    others = np.arange(len(event.words))
    others = others[(others != event.child) & (others != event.donor)]
    k = min(len(others), 12)
    negatives = rng.choice(others, k, replace=False) if len(others) > k else others
    endpoints = np.r_[event.donor, negatives]
    weights = np.ones(len(endpoints))
    if k:
        weights[1:] = len(others) / k
    return endpoints, weights


def _head(features, labels, weights, categories, default):
    if not len(labels):
        return default
    if np.all(labels == labels[0]):
        return float(labels[0])
    model = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=90, learning_rate=.10, max_leaf_nodes=15,
        min_samples_leaf=10, l2_regularization=1, max_bins=64, early_stopping=False,
        random_state=_SEED, categorical_features=categories,
    )
    return model.fit(features, labels, sample_weight=weights)


def _probability(head, features, adjustment=0.):
    if isinstance(head, float):
        return np.full(len(features), head)
    return expit(head.decision_function(features) + adjustment)


def _voice_example(pair, is_child):
    return np.column_stack((pair, np.full(len(pair), is_child, np.float32)))


@dataclass
class SubjectRouter:
    geometry: bool
    _optics: tuple[_Optics, ...] | None
    _gate: float | HistGradientBoostingClassifier
    _prior_log_odds: float
    _donor: float | HistGradientBoostingClassifier
    _voice: float | HistGradientBoostingClassifier

    @classmethod
    def fit(cls, rows, *, geometry=False):
        """Consume (word images, marked child, donor or n, donor role, child role) once."""
        with _THREADS.limit(limits=1):
            return cls._fit(rows, geometry)

    @classmethod
    def _fit(cls, rows, geometry):
        events, lexicon, endings, last_cells = _read(rows, geometry)
        optics = None
        if not geometry:
            optics, identities = _fit_optics(events, lexicon, endings, last_cells)

        gate_width = 3 if geometry else _GATE_CATEGORIES.stop
        pair_width = 8 if geometry else _PAIR_CATEGORIES.stop
        gate_x = np.empty((len(events), gate_width), np.float32)
        gate_y = np.asarray([e.routed for e in events])
        choices = sum(min(len(e.words) - 1, 13) for e in events if e.routed)
        roles = sum((e.child_role is not None) + (e.donor_role is not None)
                    for e in events if e.routed)
        donor_x = np.empty((choices, pair_width), np.float32)
        donor_y = np.zeros(choices, dtype=bool)
        donor_w = np.empty(choices)
        voice_x = np.empty((roles, pair_width + 1), np.float32)
        voice_y = np.empty(roles, dtype=bool)

        rng = np.random.default_rng(_SEED)
        start = voice_index = 0
        for i, e in enumerate(events):
            page = None
            if not geometry:
                page = _Page.build(optics[e.fold].rates[0][e.words], identities[e.words])
            n = len(e.words)
            gate_x[i] = _gate_features(n, e.child, page)
            if not e.routed:
                continue
            endpoints, weights = _sample(e, rng)
            block = slice(start, start + len(weights))
            pairs = _pair_features(n, e.child, endpoints, page)
            donor_x[block] = pairs
            donor_y[start] = True  # The mandatory true donor is first.
            donor_w[block] = weights
            start = block.stop
            if e.donor_role is not None:
                voice_x[voice_index] = _voice_example(pairs[:1], False)[0]
                voice_y[voice_index] = e.donor_role
                voice_index += 1
            if e.child_role is not None:
                reverse = _pair_features(n, e.donor, np.array([e.child]), page)
                voice_x[voice_index] = _voice_example(reverse, True)[0]
                voice_y[voice_index] = e.child_role
                voice_index += 1

        gate_w, adjustment = None, 0.
        positive = int(gate_y.sum())
        negative = len(events) - positive
        if positive and negative:
            gate_w = np.where(gate_y, len(events) / (2 * positive), len(events) / (2 * negative))
            adjustment = np.log(positive / negative)
        gate_cats = None if geometry else list(_GATE_CATEGORIES)
        pair_cats = None if geometry else list(_PAIR_CATEGORIES)
        gate = _head(gate_x, gate_y, gate_w, gate_cats, 0.)
        donor = _head(donor_x, donor_y, donor_w, pair_cats, .5)
        voice = _head(voice_x, voice_y, None, pair_cats, 0.)
        return cls(bool(geometry), optics, gate, adjustment, donor, voice)

    def route(self, words, predicate):
        """Return donor, donor role, child role and the joint donor/direct distribution."""
        keys = _ink(words)
        n = len(keys)
        p = _position(predicate, n - 1)
        mass = np.zeros(n + 1)
        if n == 1 or (isinstance(self._gate, float) and self._gate == 0):
            mass[n] = 1.
            return None, None, None, mass
        page = None if self.geometry else _Page.build(*self._optics[_page_fold(keys)].page(keys))
        with _THREADS.limit(limits=1):
            gate = _probability(self._gate, _gate_features(n, p, page)[None], self._prior_log_odds)[0]
            endpoints = np.delete(np.arange(n), p)
            pairs = _pair_features(n, p, endpoints, page)
            logits = (np.zeros(len(endpoints)) if isinstance(self._donor, float)
                      else self._donor.decision_function(pairs))
            mass[endpoints] = gate * softmax(logits)
            mass[n] = 1. - gate
            donor = int(np.argmax(mass))
            if donor == n:
                return None, None, None, mass
            selected = pairs[np.searchsorted(endpoints, donor)][None]
            reverse = _pair_features(n, donor, np.array([p]), page)
            voices = np.vstack((_voice_example(selected, False), _voice_example(reverse, True)))
            donor_role, child_role = _probability(self._voice, voices) > .5
            return donor, int(donor_role), int(child_role), mass

    def save(self, path):
        """Atomically replace a trusted local estimator file at the exact path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / "model"
            with temporary.open("wb") as stream:
                pickle.dump(self, stream, protocol=5)
            temporary.replace(path)

    @classmethod
    def load(cls, path):
        """Restore a trusted file written by save with a compatible sklearn version."""
        with Path(path).open("rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, cls):
            raise ValueError("Expected a saved SubjectRouter")
        return model
