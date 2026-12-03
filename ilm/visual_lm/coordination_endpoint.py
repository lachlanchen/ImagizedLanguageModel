"""Source-only optical location and endpoint scores for repeated initial spans."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from pathlib import Path
import pickle

import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

HASHER = FeatureHasher(n_features=1 << 18, input_type="string", alternate_sign=False)
CELL = 1024


@lru_cache(maxsize=2048)
def glyph_key(raw):
    return sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class Word:
    key: str
    first: str
    last: str
    ending: str
    width: int

    @classmethod
    def read(cls, raw):
        if not raw or len(raw) % CELL:
            raise ValueError("Expected one or more native glyph cells")
        return cls(
            sha256(raw).hexdigest(),
            glyph_key(raw[:CELL]),
            glyph_key(raw[-CELL:]),
            glyph_key(raw[-3 * CELL :]),
            len(raw) // CELL,
        )


EDGE = Word("-", "-", "-", "-", 0)


def supervision(source, first, second, dot, discourse_type):
    """Return a representable (cut, resume, copied length) given training or scoring references."""
    c = len(first) - 1
    if (
        discourse_type != "SINGLE_VP_COORD"
        or not 1 <= c < len(source)
        or first[-1] != dot
        or first[:-1] != source[:c]
    ):
        return None
    suffix = 0
    while (
        suffix < min(len(source) - c, len(second))
        and source[-1 - suffix] == second[-1 - suffix]
    ):
        suffix += 1
    r, k = len(source) - suffix, len(second) - suffix
    if suffix and 1 <= r - c <= 3 and 1 <= k <= c and second[:k] == source[:k]:
        return c, r, k
    return None


def around(words, index):
    return words[index] if 0 <= index < len(words) else EDGE


def features(words, c, r, end=None):
    """All categorical features are available on the source page."""
    end_task = end is not None
    at = end if end_task else c
    local = [around(words, at + i) for i in (-2, -1, 0, 1, 2)]
    tail = [around(words, r + i) for i in range(2)]
    context = local + tail + [words[0], words[1], words[c]]
    out = [
        f"d{r-c}",
        f"n{min(len(words)//5,20)}",
        f"cut{min(c,20)}",
        f"tail{min(len(words)-r,12)}",
        f"pos{10*c//len(words)}",
    ]
    for i, w in enumerate(context):
        out.extend(
            (
                f"{i}w{w.key}",
                f"{i}f{w.first}",
                f"{i}l{w.last}",
                f"{i}s{w.ending}",
                f"{i}n{min(w.width,12)}",
            )
        )
    for i, j in (
        (1, 2),
        (2, 3),
        (0, 1),
        (3, 4),
        (5, 6),
        (2, 5),
        (1, 5),
        (5, 9),
        (7, 2),
    ):
        a, b = context[i], context[j]
        out.extend((f"p{i}/{j}{a.key}/{b.key}", f"s{i}/{j}{a.ending}/{b.ending}"))
    if end_task:
        out.extend(
            (
                f"len{min(end,24)}",
                f"left{min(c-end,12)}",
                f"right{int(local[2].key==tail[0].key)}",
                f"dist{min(end,12)}/{local[2].ending}",
                f"head{words[0].key}/{min(end,16)}",
            )
        )
    return out


def sites(words, patterns):
    keys = tuple(w.key for w in words)
    for c in range(1, len(keys) - 1):
        for width in (1, 2, 3):
            r = c + width
            if r < len(keys) and keys[c:r] in patterns:
                yield c, r


def training_examples(pages, patterns, endpoint):
    for words, label in pages:
        if endpoint:
            if label is not None:
                c, r, k = label
                if tuple(w.key for w in words[c:r]) in patterns:
                    for e in range(1, c + 1):
                        yield features(words, c, r, e), int(e == k)
        else:
            for c, r in sites(words, patterns):
                yield (
                    features(words, c, r),
                    int(label is not None and (c, r) == label[:2]),
                )


def fit_logit(examples):
    blocks, labels = [], []
    while batch := list(islice(examples, 4096)):
        x, y = zip(*batch)
        blocks.append(HASHER.transform(x))
        labels.extend(y)
    X = vstack(blocks, format="csr")
    del blocks
    y = np.asarray(labels, dtype=np.int8)
    model = LogisticRegression(C=1.0, solver="liblinear", max_iter=100, random_state=1)
    model.fit(X, y)
    return model, dict(
        positives=int(y.sum()),
        negatives=int(len(y) - y.sum()),
        iterations=int(model.n_iter_[0]),
    )


@dataclass
class CoordinationEndpointWriter:
    patterns: frozenset
    site_model: LogisticRegression
    endpoint_model: LogisticRegression
    period: bytes
    metadata: dict

    @classmethod
    def fit(cls, pages, period):
        counts = Counter(
            tuple(w.key for w in words[label[0] : label[1]])
            for words, label in pages
            if label
        )
        patterns = frozenset(k for k, v in counts.items() if v >= 8)
        site, site_counts = fit_logit(training_examples(pages, patterns, False))
        endpoint, end_counts = fit_logit(training_examples(pages, patterns, True))
        positives = sum(counts.values())
        info = dict(
            pages=len(pages),
            positives=positives,
            negative_pages=len(pages) - positives,
            delimiter_types=len(patterns),
            below_delimiter_support=sum(
                v for k, v in counts.items() if k not in patterns
            ),
            site=site_counts,
            endpoint=end_counts,
        )
        return cls(patterns, site, endpoint, period, info)

    def plan(self, words):
        words = tuple(map(Word.read, words))
        options = list(sites(words, self.patterns))
        if not options:
            return None
        scores = self.site_model.decision_function(
            HASHER.transform(features(words, c, r) for c, r in options)
        )
        i = int(np.argmax(scores))
        if scores[i] < 0:
            return None
        c, r = options[i]
        stops = self.endpoint_model.decision_function(
            HASHER.transform(features(words, c, r, e) for e in range(1, c + 1))
        )
        return c, r, int(np.argmax(stops)) + 1

    def realize(self, words, plan, fallback, *, one_word=False):
        if plan is None:
            return fallback
        c, r, e = plan
        src = tuple(words)
        return src[:c] + (self.period,), src[: 1 if one_word else e] + src[r:]

    def save(self, path):
        with Path(path).open("xb") as f:
            pickle.dump(self, f, protocol=5)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise ValueError("Incompatible endpoint checkpoint")
        return model
