"""Read two argument positions, including absence, from aligned native word ink."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from operator import index
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import ThreadpoolController

from ilm.visual_lm.ink_spelling import cells


_SEED = 20261203
_CONTEXT = [0, 1, 4, 6, 7, 8]  # Zero-based rates from the estimator registration.
_GEOMETRY = 9
_CATEGORIES = 10
_WIDTH = _GEOMETRY + _CATEGORIES + 24 + 5 * 6 + 4 * 6 + 3
_THREADS = ThreadpoolController()


def _position(value, upper):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Expected an integer word position")
    value = index(value)
    if not 0 <= value <= upper:
        raise ValueError("Word position outside the pictured page")
    return value


@lru_cache(maxsize=4096)
def _keys(word):
    parts = cells(word)
    whole = sha256(word).digest()
    last = sha256(parts[-1]).digest() if len(parts) > 1 else whole
    ending = sha256(b"".join(parts[-2:])).digest() if len(parts) > 2 else whole
    return whole, ending, last


def _ink(words):
    if isinstance(words, (str, bytes, bytearray, memoryview)):
        raise ValueError("Expected a sequence of native word bitmaps")
    keys = [_keys(word) for word in words]
    if not keys:
        raise ValueError("Expected at least one pictured word")
    return keys


@dataclass
class _Lexicon:
    whole: dict
    ending: dict
    last: dict

    def encode(self, keys, word_endings, final_cells):
        ids = []
        for whole, ending, last in keys:
            word = self.whole.get(whole)
            if word is None:
                word = len(self.whole)
                self.whole[whole] = word
                suffix = self.ending.get(ending)
                if suffix is None:
                    suffix = len(self.ending)
                    self.ending[ending] = suffix
                    final_cells.append(self.last.setdefault(last, len(self.last)))
                word_endings.append(suffix)
            ids.append(word)
        return np.asarray(ids, dtype=np.int32)


@dataclass
class _Row:
    words: np.ndarray | range
    predicate: int
    actor: int
    undergoer: int
    fold: int


def _read(rows, geometry):
    lexicon = _Lexicon({}, {}, {})
    endings, last_cells, training = [], [], []
    for words, predicate, actor, undergoer in rows:
        keys = _ink(words)
        n = len(keys)
        predicate = _position(predicate, n - 1)
        actor = _position(actor, n)
        undergoer = _position(undergoer, n)
        if geometry:
            ids, fold = range(n), 0
        else:
            ids = lexicon.encode(keys, endings, last_cells)
            fold = sha256(b"".join(key[0] for key in keys)).digest()[0] % 4
        training.append(_Row(ids, predicate, actor, undergoer, fold))
    if not training:
        raise ValueError("Expected at least one training row")
    return training, lexicon, np.asarray(endings, np.intp), np.asarray(last_cells, np.intp)


def _count_events(rows, size):
    # Column zero holds exposures. Other columns follow the numbered registration.
    counts = np.zeros((4, size, 13), dtype=np.int32)
    for row in rows:
        words = row.words
        n, p, a, u = len(words), row.predicate, row.actor, row.undergoer
        table = counts[row.fold]
        np.add.at(table[:, 0], words, 1)
        table[words[p], 1] += 1
        if a != n and a != p:
            table[words[a], 2 if a < p else 3] += 1
        if u != n and u != p:
            table[words[u], 4 if u < p else 5] += 1
        if p:
            preceding = table[words[p - 1]]
            preceding[6] += 1
            preceding[7] += int(u < p < a)
            preceding[8] += int(a <= p - 3)
        if p < a < n:
            table[words[a - 1], 9] += 1
        if p < u < n:
            table[words[u - 1], 10] += 1
        table[words[p], 11] += int(a == n)
        table[words[p], 12] += int(u == n)
    return counts


def _pool(table, group, size):
    pooled = np.zeros((size, table.shape[1]), dtype=np.int64)
    np.add.at(pooled, group, table)
    return pooled


def _smooth(table, prior, strength):
    return ((table[:, 1:] + strength * prior) / (table[:, :1] + strength)).astype(np.float32)


def _rates(table, endings, last_cells, lexicon):
    by_ending = _pool(table, endings, len(lexicon.ending))
    by_cell = _pool(by_ending, last_cells, len(lexicon.last))
    total = by_cell.sum(axis=0)
    pooled = (total[1:] / max(1, total[0])).astype(np.float32)
    cell = _smooth(by_cell, pooled, 16)
    ending = _smooth(by_ending, cell[last_cells], 12)
    word = _smooth(table, ending[endings], 8)
    return word, ending, cell, pooled


def _categories(counts, vocabulary):
    # Other ink is 0, a missing position is 1.
    ordered = sorted(vocabulary.items(), key=lambda item: (-int(counts[item[1]]), item[0]))
    result = np.zeros(len(vocabulary), dtype=np.uint8)
    for category, (_, i) in enumerate(ordered[:48], 2):
        result[i] = category
    return result


@dataclass
class _Optics:
    lexicon: _Lexicon
    rates: tuple
    word_categories: np.ndarray
    ending_categories: np.ndarray

    def page(self, keys):
        n = len(keys)
        rates = np.empty((n, 12), np.float32)
        categories = np.zeros((n, 2), np.uint8)
        word_rates, ending_rates, cell_rates, pooled = self.rates
        for i, (whole, ending, last) in enumerate(keys):
            word = self.lexicon.whole.get(whole)
            suffix = self.lexicon.ending.get(ending)
            if suffix is not None:
                categories[i, 1] = self.ending_categories[suffix]
            if word is not None:
                categories[i, 0] = self.word_categories[word]
                rates[i] = word_rates[word]
            elif suffix is not None:
                rates[i] = ending_rates[suffix]
            else:
                cell = self.lexicon.last.get(last)
                rates[i] = pooled if cell is None else cell_rates[cell]
        return rates, categories


def _fit_optics(rows, lexicon, endings, last_cells):
    counts = _count_events(rows, len(lexicon.whole))
    total = counts.sum(axis=0)
    rates = _rates(total, endings, last_cells, lexicon)
    word_categories = _categories(total[:, 0], lexicon.whole)
    ending_counts = _pool(total[:, :1], endings, len(lexicon.ending))
    ending_categories = _categories(ending_counts[:, 0], lexicon.ending)
    optics = _Optics(lexicon, rates, word_categories, ending_categories)
    crossfit = [_rates(total - fold, endings, last_cells, lexicon)[0] for fold in counts]
    categories = np.column_stack((word_categories, ending_categories[endings]))
    return optics, crossfit, categories


def _features(n, p, candidates, page):
    present = candidates != n
    delta = np.where(present, candidates - p, 0)
    geometry = (n, p, n - 1 - p, ~present, np.where(present, candidates, -1),
                np.where(present, n - 1 - candidates, -1), delta, np.abs(delta), np.sign(delta))
    width = _GEOMETRY if page is None else _WIDTH
    x = np.empty((len(candidates), width), dtype=np.float32)
    for i, column in enumerate(geometry):
        x[:, i] = column
    if page is None:
        return x

    rates, categories = page
    rates = np.vstack((rates, np.zeros(12, np.float32)))
    categories = np.vstack((categories, np.ones(2, np.uint8)))
    beside = []
    for offset in (-1, 0, 1):
        shifted = candidates + offset
        beside.append(np.where(present & (shifted >= 0) & (shifted < n), shifted, n))
    around = [j if 0 <= j < n else n for j in range(p - 2, p + 3)]

    col = _GEOMETRY
    for indices in (*beside, *around):
        x[:, col] = categories[indices, 0]
        col += 1
    x[:, col] = categories[candidates, 1]
    x[:, col + 1] = categories[p, 1]
    col += 2
    for indices in (candidates, p):
        x[:, col:col + 12] = rates[indices]
        col += 12
    context = rates[:, _CONTEXT]
    for indices in (beside[0], beside[2], around[0], around[1], around[3]):
        x[:, col:col + 6] = context[indices]
        col += 6

    # Accumulate outwards once per side. Shift by one to exclude the candidate.
    sums = np.zeros_like(context)
    maxima = np.zeros_like(context)
    for side in (np.arange(p - 1, -1, -1), np.arange(p + 1, n)):
        if len(side):
            values = context[side]
            sums[side[1:]] = values[:-1].cumsum(axis=0)
            maxima[side[1:]] = np.maximum.accumulate(values[:-1], axis=0)
            x[:, col:col + 6] = values.max(axis=0)
        else:
            x[:, col:col + 6] = 0
        col += 6
    x[:, col:col + 6] = sums[candidates]
    x[:, col + 6:col + 12] = maxima[candidates]
    col += 12
    earlier = np.flatnonzero(rates[:p, 0] >= 0.10)
    x[:, col:] = 0
    if earlier.size:
        x[:, col] = 1
        x[:, col + 1] = earlier[-1] - p
        x[:, col + 2] = np.where(present, earlier[-1] - candidates, 0)
    return x


def _sample(row, rng):
    n = len(row.words)
    required = sorted({n, row.actor, row.undergoer})
    other = np.array([i for i in range(n) if i not in required], dtype=np.intp)
    if len(other) <= 5:
        return np.arange(n + 1), np.ones(n + 1)
    choices = np.concatenate((required, rng.choice(other, size=5, replace=False)))
    weights = np.ones(len(choices))
    weights[len(required):] = len(other) / 5
    return choices, weights


def _fit_decision(features, labels, weights, geometry):
    if np.all(labels == labels[0]):
        return None  # Constant odds cancel in a softmax.
    estimator = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=80, learning_rate=0.1, max_leaf_nodes=15,
        min_samples_leaf=10, l2_regularization=1, max_bins=64, early_stopping=False,
        random_state=_SEED,
        categorical_features=None if geometry else list(range(_GEOMETRY, _GEOMETRY + _CATEGORIES)),
    )
    return estimator.fit(features, labels, sample_weight=weights)


@dataclass
class ArgumentReader:
    """Two conditional argument distributions. The last entry denotes absence."""

    geometry: bool
    _optics: _Optics | None
    _decisions: tuple

    @classmethod
    def fit(cls, rows, *, geometry=False):
        """Fit from a single pass over (word bitmaps, predicate, actor, undergoer)."""
        training, lexicon, endings, last_cells = _read(rows, geometry)
        optics = None
        if not geometry:
            optics, crossfit, categories = _fit_optics(training, lexicon, endings, last_cells)
        capacity = sum(min(len(row.words) + 1, 8) for row in training)
        features = np.empty((capacity, _GEOMETRY if geometry else _WIDTH), np.float32)
        labels = np.empty((capacity, 2), np.bool_)
        weights = np.empty(capacity)
        rng = np.random.default_rng(_SEED)
        start = 0
        for row in training:
            candidates, w = _sample(row, rng)
            block = slice(start, start + len(candidates))
            page = None
            if not geometry:
                page = crossfit[row.fold][row.words], categories[row.words]
            features[block] = _features(len(row.words), row.predicate, candidates, page)
            labels[block, 0] = candidates == row.actor
            labels[block, 1] = candidates == row.undergoer
            weights[block] = w
            start = block.stop
        del training
        if not geometry:
            del crossfit, categories
        with _THREADS.limit(limits=1):
            decisions = tuple(_fit_decision(features[:start], target, weights[:start], geometry)
                              for target in labels[:start].T)
        return cls(geometry, optics, decisions)

    def predict(self, words, predicate):
        """Return actor and undergoer probabilities in page order followed by absence."""
        keys = _ink(words)
        n = len(keys)
        p = _position(predicate, n - 1)
        page = None if self.geometry else self._optics.page(keys)
        features = _features(n, p, np.arange(n + 1), page)
        results = []
        with _THREADS.limit(limits=1):
            for decision in self._decisions:
                logits = np.zeros(n + 1) if decision is None else decision.decision_function(features)
                mass = np.exp(logits - logits.max())
                results.append(mass / mass.sum())
        return tuple(results)

    def save(self, path):
        """Atomically replace a trusted local model file, preserving the exact path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / "model"
            with temporary.open("wb") as stream:
                pickle.dump(self, stream, protocol=5)
            temporary.replace(path)

    @classmethod
    def load(cls, path):
        """Restore a trusted reader saved with the same estimator and sklearn version."""
        with Path(path).open("rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, cls):
            raise ValueError("Expected a saved ArgumentReader")
        return model
