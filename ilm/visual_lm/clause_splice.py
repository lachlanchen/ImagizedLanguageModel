"""Write two native clauses with learned cut, resume and contiguous copy addresses."""

from dataclasses import dataclass
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .event_arguments import _Lexicon, _Optics, _THREADS, _categories, _ink, _keys, _pool, _rates
from .subject_route import _page_fold


_HEADS = ("cut", "resume", "copy", "start", "end")
_ANCHORS = (0, 1, 1, 2, 3)
_SEED = 20261203
_OFFSETS = np.arange(-2, 3)
_INTERVAL = [2, 3, 6, 7, 8]
_RATE_COUNT = 12


def _words(sequence):
    if isinstance(sequence, (bytes, str, bytearray, memoryview)):
        raise ValueError("Expected a sequence of native word images")
    words = tuple(sequence)
    for word in words:
        _keys(word)  # Bounded native-cell validation and optical hash cache.
    return words


def align(words, targets, period):
    """Return the shortest, then leftmost, exact copied opening or None."""
    _keys(period)
    words = _words(words)
    first, second = (_words(target) for target in targets)
    n, m = len(words), len(second)
    cut = len(first) - 1
    if not (1 <= cut < n and 1 <= m <= n):
        return None
    if first[-1] != period or words[:cut] != first[:-1]:
        return None

    matched = 0
    for source, target in zip(reversed(words), reversed(second)):
        if source != target:
            break
        matched += 1
    resume = max(cut, n - matched)
    if resume == n:
        return None
    length = m - (n - resume)
    if length == 0:
        return cut, resume, 0, 0
    opening = second[:length]
    for start in range(n - m + 1):
        if words[start:start + length] == opening:
            return cut, resume, start, start + length
    return None


@dataclass
class _Example:
    words: np.ndarray
    plan: tuple[int, int, int, int]
    fold: int

    @property
    def copied(self):
        return self.plan[2] < self.plan[3]


def _read(samples, period):
    _keys(period)
    seen = 0
    lexicon = _Lexicon({}, {}, {})
    endings, last_cells, examples = [], [], []
    for _, words, targets in samples:
        seen += 1
        words = tuple(words)
        plan = align(words, targets, period)
        if plan is None:
            continue
        keys = _ink(words)
        ids = lexicon.encode(keys, endings, last_cells)
        examples.append(_Example(ids, plan, _page_fold(keys)))
    if not examples:
        raise ValueError(f"No reachable two-clause target among {seen} supplied pages")
    return seen, examples, lexicon, np.asarray(endings, np.intp), np.asarray(last_cells, np.intp)


def _counts(examples, vocabulary_size):
    table = np.zeros((4, vocabulary_size, _RATE_COUNT + 1), np.int32)
    for example in examples:
        c, r, s, e = example.plan
        w = example.words
        counts = table[example.fold]
        np.add.at(counts[:, 0], w, 1)
        counts[w[c], 1] += 1
        counts[w[c - 1], 2] += 1
        np.add.at(counts[:, 3], w[c:r], 1)
        counts[w[r], 4] += 1
        counts[w[r - 1], 5] += 1
        if s == e:
            counts[w[r], 11] += 1
            continue
        counts[w[r], 6] += 1
        counts[w[s], 7] += 1
        counts[w[e - 1], 8] += 1
        np.add.at(counts[:, 9], w[s:e], 1)
        counts[w[e], 10] += 1
        if s:
            counts[w[s - 1], 12] += 1
    return table


def _optics(examples, lexicon, endings, last_cells):
    counts = _counts(examples, len(lexicon.whole))
    total = counts.sum(axis=0)
    whole_ids = _categories(total[:, 0], lexicon.whole)
    pooled = _pool(total[:, :1], endings, len(lexicon.ending))
    ending_ids = _categories(pooled[:, 0], lexicon.ending)
    tables = tuple(
        _Optics(lexicon, _rates(total - fold, endings, last_cells, lexicon), whole_ids, ending_ids)
        for fold in counts
    )
    return tables, np.column_stack((whole_ids, ending_ids[endings]))


def _layout(anchors):
    # Candidate and first word, followed by one fixed-width block per conditioning address.
    numeric = 4 + 6 * _RATE_COUNT + anchors * (4 + _RATE_COUNT + len(_INTERVAL))
    categories = 8 + 2 * anchors
    return numeric, numeric + categories


@dataclass
class _Page:
    rates: np.ndarray
    identities: np.ndarray
    prefix_sum: np.ndarray

    @classmethod
    def build(cls, rates, identities):
        sums = np.zeros((len(rates) + 1, len(_INTERVAL)), np.float64)
        np.cumsum(rates[:, _INTERVAL], axis=0, dtype=np.float64, out=sums[1:])
        # Final row is the missing position.
        padded = np.vstack((rates, np.zeros((1, _RATE_COUNT), np.float32)))
        ids = np.vstack((identities, np.ones((1, 2), np.uint8)))
        return cls(padded, ids, sums)

    @property
    def length(self):
        return len(self.rates) - 1

    def features(self, positions, anchors):
        n = self.length
        local = positions[:, None] + _OFFSETS
        local = np.where((local < 0) | (local >= n), n, local)
        numeric, width = _layout(len(anchors))
        x = np.empty((len(positions), width), np.float32)
        x[:, :4] = np.column_stack((np.full_like(positions, n), positions,
                                    n - 1 - positions, positions / (n - 1)))
        col = 4 + 5 * _RATE_COUNT
        x[:, 4:col] = self.rates[local].reshape(len(positions), -1)
        x[:, col:col + _RATE_COUNT] = self.rates[0]
        col += _RATE_COUNT
        ident = numeric
        x[:, ident:ident + 5] = self.identities[local, 0]
        x[:, ident + 5:ident + 7] = self.identities[local[:, 1:3], 1]
        x[:, ident + 7] = self.identities[0, 0]
        ident += 8
        for anchor in anchors:
            delta = positions - anchor
            x[:, col] = anchor
            x[:, col + 1:col + 4] = np.column_stack((delta, abs(delta), np.sign(delta)))
            col += 4
            x[:, col:col + _RATE_COUNT] = self.rates[anchor]
            col += _RATE_COUNT
            hi = np.maximum(positions, anchor)
            lo = np.minimum(hi, np.minimum(positions, anchor) + 1)
            x[:, col:col + len(_INTERVAL)] = (
                (self.prefix_sum[hi] - self.prefix_sum[lo]) / np.maximum(hi - lo, 1)[:, None]
            )
            col += len(_INTERVAL)
            x[:, ident:ident + 2] = self.identities[[anchor - 1 if anchor else n, anchor], 0]
            ident += 2
        return x


def _choices(lo, stop, gold, rng):
    """Keep the gold address and up to four uniformly sampled other addresses."""
    others = np.arange(lo, stop - 1)
    others += others >= gold
    k = min(4, len(others))
    negatives = rng.choice(others, k, replace=False) if k < len(others) else others
    positions = np.r_[gold, negatives]
    weights = np.ones(len(positions))
    if k:
        weights[1:] = len(others) / k
    return positions, weights


def _task(head, n, plan):
    cut, resume, start, end = plan
    if head == "cut":
        return 1, n, cut, ()
    if head == "resume":
        return cut, n, resume, (cut,)
    if head == "copy":
        return resume, resume + 1, resume, (cut,)
    if head == "start":
        return 0, resume, start, (cut, resume)
    return start + 1, resume + 1, end, (cut, resume, start)


def _fit_head(index, examples, optics, identities):
    head = _HEADS[index]
    if head in ("start", "end"):
        examples = [e for e in examples if e.copied]
    if not examples:
        return 0.
    numeric, width = _layout(_ANCHORS[index])
    capacity = len(examples) * (1 if head == "copy" else 5)
    x = np.empty((capacity, width), np.float32)
    y = np.zeros(capacity, dtype=bool)
    weights = np.empty(capacity)
    rng = np.random.default_rng(_SEED + index)
    used = 0
    for event in examples:
        w = event.words
        page = _Page.build(optics[event.fold].rates[0][w], identities[w])
        lo, stop, gold, anchors = _task(head, len(w), event.plan)
        if head == "copy":
            positions, sample_weights = np.array([gold]), 1.
            y[used] = event.copied
        else:
            positions, sample_weights = _choices(lo, stop, gold, rng)
            y[used] = True
        block = slice(used, used + len(positions))
        x[block] = page.features(positions, anchors)
        weights[block] = sample_weights
        used = block.stop
    y = y[:used]
    if np.all(y == y[0]):
        # Only the sign is used for the gate; a constant pointer ties its positions.
        return 1. if y[0] else -1.
    model = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=70, learning_rate=.10, max_leaf_nodes=15,
        min_samples_leaf=10, l2_regularization=1, max_bins=64, early_stopping=False,
        random_state=_SEED + index, categorical_features=list(range(numeric, width)),
    )
    return model.fit(x[:used], y, sample_weight=weights[:used])


def _scores(head, page, choices, anchors):
    if isinstance(head, float):
        return np.full(len(choices), head)
    return head.decision_function(page.features(choices, anchors))


def _best(head, page, lo, stop, anchors):
    if lo + 1 == stop or isinstance(head, float):
        return lo
    choices = np.arange(lo, stop)
    return lo + int(np.argmax(_scores(head, page, choices, anchors)))


@dataclass
class ClauseSpliceWriter:
    period: bytes
    n_seen: int
    n_aligned: int
    n_copied: int
    _optics: tuple
    _heads: tuple

    @classmethod
    def fit(cls, samples, *, period: bytes):
        """Consume the supplied native revision stream once and fit only exact actions."""
        with _THREADS.limit(limits=1):
            seen, examples, lexicon, endings, last_cells = _read(samples, period)
            optics, identities = _optics(examples, lexicon, endings, last_cells)
            heads = tuple(_fit_head(i, examples, optics, identities) for i in range(len(_HEADS)))
        return cls(period, seen, len(examples), sum(e.copied for e in examples), optics, heads)

    def plan(self, words):
        """Decode zero-based cut, resume, copy start and exclusive copy end."""
        keys = _ink(words)
        if len(keys) < 2:
            raise ValueError("Two nonempty source bases require at least two words")
        page = _Page.build(*self._optics[_page_fold(keys)].page(keys))
        cut_head, resume_head, gate, start_head, end_head = self._heads
        with _THREADS.limit(limits=1):
            cut = _best(cut_head, page, 1, page.length, ())
            resume = _best(resume_head, page, cut, page.length, (cut,))
            if _scores(gate, page, np.array([resume]), (cut,))[0] <= 0:
                return cut, resume, 0, 0
            start = _best(start_head, page, 0, resume, (cut, resume))
            end = _best(end_head, page, start + 1, resume + 1, (cut, resume, start))
        return cut, resume, start, end

    def write(self, words, *, copy=True):
        """Write both native tuples; disabling copy preserves both decoded boundaries."""
        words = tuple(words)
        cut, resume, start, end = self.plan(words)
        opening = words[start:end] if copy else ()
        return words[:cut] + (self.period,), opening + words[resume:]

    def save(self, path):
        """Atomically replace the trusted local estimator file at the exact path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / "model"
            with tmp.open("wb") as stream:
                pickle.dump(self, stream, protocol=5)
            tmp.replace(path)

    @classmethod
    def load(cls, path):
        """Restore a trusted file created by save with a compatible sklearn version."""
        with Path(path).open("rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, cls):
            raise ValueError("Expected a saved ClauseSpliceWriter")
        return model
