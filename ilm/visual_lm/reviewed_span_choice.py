"""Learn the grammaticality and source fidelity of complete native-image productions."""

from collections import Counter
from hashlib import sha256
from itertools import chain
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import read_runs
from ilm.visual_lm.span_image_writer import MODEL, SpanImageWriter
from ilm.visual_lm.visual_span_grammar import _positions, _render, _unique_binding

BOS, EOS, UNKNOWN = -1, -2, -3
FEATURES = (
    "length_ratio",
    "shorter_clause",
    "length_imbalance",
    "shared_source_types",
    "source_coverage",
    "source_count_coverage",
    "extra_word_fraction",
    "source_edges_lost",
    "target_edges_new",
    "internal_repetition",
    "adjacent_repeat",
    "same_opening",
    "mean_logp",
    "lower_decile_logp",
    "opening_logp",
    "changed_edge_logp",
)


def candidates(grammar, source, limit=16):
    """Use the same applicability and priority order as the original writer."""
    words = tuple(source)
    if not words or limit < 1:
        raise ValueError("Expected input ink and a positive candidate bound")
    positions = _positions(words)
    distinct = set()
    for idx in sorted(i for w in positions for i in grammar._by_literal.get(w, ())):
        binding = _unique_binding(grammar._blocks[idx], words, positions)
        if binding is not None:
            groups = _render(grammar.rules[idx].groups, binding)
            if groups not in distinct:
                distinct.add(groups)
                yield idx, groups
                if len(distinct) == limit:
                    return
    if not distinct:
        yield None, (words,)


class Fluency:
    def __init__(self, words, edges):
        self.words = words
        self.edges = edges
        self.total = sum(words.values())
        self.context = Counter()
        for (previous, _), n in edges.items():
            self.context[previous] += n

    @classmethod
    def fit(cls, sources):
        counts = Counter(chain.from_iterable(sources))
        words, edges = Counter(), Counter()
        for line in sources:
            prev = BOS
            for w in line:
                dest = w if counts[w] >= 2 else UNKNOWN
                words[dest] += 1
                edges[prev, dest] += 1
                prev = dest
            words[EOS] += 1
            edges[prev, EOS] += 1
        return cls(words, edges)

    def logp(self, previous, word):
        a = previous if previous == BOS or previous in self.words else UNKNOWN
        b = word if word in self.words else UNKNOWN
        base = (self.words.get(b, 0) + 0.5) / (self.total + 0.5 * (len(self.words) + 1))
        return np.log((self.edges.get((a, b), 0) + 8 * base) / (self.context[a] + 8))


def features(source, groups, fluency):
    src = Counter(source)
    words = list(chain.from_iterable(groups))
    if not words or not source or not all(groups):
        raise ValueError("Source and clauses must contain ink")
    target = Counter(words)
    common = sum((src & target).values())
    source_edges = Counter(zip(source, source[1:]))
    edges = Counter(e for g in groups for e in zip(g, g[1:]))
    copied_edges = sum((source_edges & edges).values())
    lengths = [len(g) for g in groups]
    scores, opening, new_edges = [], [], []
    for g in groups:
        previous = BOS
        for word in (*g, EOS):
            score = fluency.logp(previous, word)
            scores.append(score)
            if previous == BOS:
                opening.append(score)
            elif word != EOS and (previous, word) not in source_edges:
                new_edges.append(score)
            previous = word
    n = len(words)
    return np.array(
        (
            n / len(source),
            min(lengths) / n,
            (max(lengths) - min(lengths)) / n,
            len(target.keys() & src.keys()) / len(target),
            len(target.keys() & src.keys()) / len(src),
            common / len(source),
            (n - common) / n,
            1 - copied_edges / max(1, sum(source_edges.values())),
            1 - copied_edges / max(1, sum(edges.values())),
            (n - len(target)) / n,
            sum(v for (a, b), v in edges.items() if a == b) / n,
            float(len(groups) > 1 and groups[0][0] == groups[1][0]),
            np.mean(scores),
            np.quantile(scores, 0.1),
            np.mean(opening),
            np.mean(new_edges) if new_edges else np.mean(scores),
        ),
        dtype=np.float64,
    )


class Choice:
    def __init__(self, fluency, center, scale, axes):
        self.fluency = fluency
        self.center, self.scale, self.axes = map(np.asarray, (center, scale, axes))

    @classmethod
    def fit(cls, fluency, samples):
        X = np.stack([features(s, g, fluency) for s, g, _ in samples])
        Y = np.stack([v for _, _, v in samples])
        if (
            Y.shape != (len(X), 2)
            or not np.isfinite(Y).all()
            or np.any((Y < 0) | (Y > 1))
        ):
            raise ValueError("Two reviewer-averaged target axes required")
        center, scale = X.mean(0), X.std(0)
        scale[scale < 1e-8] = 1
        X = np.column_stack((np.ones(len(X)), (X - center) / scale))
        axes = []
        for y in Y.T:

            def objective(w):
                z = X @ w
                error = np.logaddexp(0, z).sum() - y @ z + 0.5 * (w[1:] @ w[1:])
                gradient = X.T @ (expit(z) - y)
                gradient[1:] += w[1:]
                return error, gradient

            fit = minimize(
                objective,
                np.zeros(X.shape[1]),
                jac=True,
                method="L-BFGS-B",
                options={"ftol": 1e-12, "maxiter": 500},
            )
            if not fit.success:
                raise ArithmeticError(fit.message)
            axes.append(fit.x)
        return cls(fluency, center, scale, axes)

    def choose(self, grammar, source):
        options = list(candidates(grammar, source))
        scores = []
        for _, groups in options:
            x = (features(source, groups, self.fluency) - self.center) / self.scale
            scores.append(self.axes[:, 0] + self.axes[:, 1:] @ x)
        logits = np.stack(scores)
        idx = int(np.argmax(-np.logaddexp(0, -logits).sum(1)))
        return options, idx, expit(logits)

    def save(self, path, literal_ids, word_ink):
        vocab = {i for i in self.fluency.words if i >= 0} | set(literal_ids)
        addresses = {sha256(word_ink(i)).hexdigest(): int(i) for i in sorted(vocab)}
        if len(addresses) != len(vocab):
            raise ValueError("Ambiguous optical address")
        payload = dict(
            features=FEATURES,
            center=self.center.tolist(),
            scale=self.scale.tolist(),
            axes=self.axes.tolist(),
            addresses=addresses,
            counts=list(self.fluency.words.items()),
            edges=[[a, b, n] for (a, b), n in self.fluency.edges.items()],
        )
        with Path(path).open("xb") as f, gzip.GzipFile(
            fileobj=f, filename="", mode="wb", mtime=0
        ) as z:
            z.write(json.dumps(payload, separators=(",", ":")).encode())


class ReviewedWriter:
    def __init__(self, file, parent=MODEL):
        self.parent = SpanImageWriter(parent)
        with gzip.open(file, "rt") as stream:
            p = json.load(stream)
        if tuple(p["features"]) != FEATURES:
            raise ValueError("Incompatible feature order")
        self.address = p["addresses"]
        if any(
            self.address.get(sha256(ink).hexdigest()) != i
            for i, ink in self.parent.literals.items()
        ):
            raise ValueError("Mismatched parent literal bank")
        self.start = max(self.address.values()) + 1
        self.model = Choice(
            Fluency(Counter(dict(p["counts"])), {(a, b): n for a, b, n in p["edges"]}),
            p["center"],
            p["scale"],
            p["axes"],
        )

    def encode_page(self, page):
        words = [w for line in read_runs(page) for w in line]
        local = {}
        ids = []
        ink = dict(self.parent.literals)
        for w in words:
            addr = self.address.get(sha256(w).hexdigest())
            if addr is None:
                addr = local.setdefault(w, self.start + len(local))
            ink[addr] = w
            ids.append(addr)
        return ids, ink

    def answer(self, page):
        ids, ink = self.encode_page(page)
        options, selected, _ = self.model.choose(self.parent.grammar, ids)
        rule, groups = options[selected]
        return render_answer([[ink[w] for w in g] for g in groups]), rule
