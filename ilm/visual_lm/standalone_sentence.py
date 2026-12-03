"""Learn local revisions of a selected sentence from an article's pictured words."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import log1p

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

FIELDS = ("title", "section", "before", "after")
BOS, EOS = "<", ">"
MAX_OLD = 8
HASH_DIM = 2**17


def ink_key(blob):
    return sha256(blob).hexdigest()


@dataclass(frozen=True)
class Page:
    title: tuple
    section: tuple
    before: tuple
    sentence: tuple
    after: tuple

    def with_context(self, other):
        return Page(
            other.title, other.section, other.before, self.sentence, other.after
        )


def title_starts(source, answer, title):
    """For a fixed inserted title, its two surrounding target spans determine the cut."""
    starts = []
    for left in range(len(answer) - len(title) + 1):
        if answer[left : left + len(title)] != title:
            continue
        after = answer[left + len(title) :]
        right = len(source) - len(after)
        if left <= right and source[:left] == answer[:left] and source[right:] == after:
            starts.append((left, right))
    return starts


def difference(source, answer):
    """The smallest single replacement after preserving both equal edges."""
    lo = 0
    while lo < min(len(source), len(answer)) and source[lo] == answer[lo]:
        lo += 1
    right = 0
    while (
        right < min(len(source), len(answer)) - lo
        and source[-1 - right] == answer[-1 - right]
    ):
        right += 1
    return lo, len(source) - right, answer[lo : len(answer) - right]


@dataclass(frozen=True)
class Span:
    field: str
    mode: str
    offset: int
    extent: int

    def read(self, page):
        field = getattr(page, self.field)
        if self.mode == "trim":
            start, end = self.offset, len(field) - self.extent
        elif self.mode == "start":
            start, end = self.offset, self.offset + self.extent
        else:
            end = len(field) - self.offset
            start = end - self.extent
        return field[start:end] if 0 <= start < end <= len(field) else ()


@dataclass(frozen=True)
class Replacement:
    prefix: tuple
    pointer: Span | None
    suffix: tuple

    def read(self, page):
        if self.pointer is None:
            return self.prefix
        span = self.pointer.read(page)
        return self.prefix + span + self.suffix if span else None


def describe(page, new):
    """Induce literal and context-pointer edits that reproduce these observed ink runs."""
    if len(new) <= 12:
        yield Replacement(new, None, ())
    best = 0
    descriptions = set()
    for field in FIELDS:
        words = getattr(page, field)
        for left in range(min(3, len(new) - 1) + 1):
            for right in range(min(3, len(new) - left - 1) + 1):
                width = len(new) - left - right
                if width < best or width > len(words):
                    continue
                match = new[left : left + width]
                # Edge-relative anchors can generalize to an unseen context length.
                for start in set(range(min(4, len(words) - width) + 1)) | set(
                    range(max(0, len(words) - width - 4), len(words) - width + 1)
                ):
                    if words[start : start + width] != match:
                        continue
                    tail = len(words) - start - width
                    pointers = []
                    if start <= 2 and tail <= 2:
                        pointers.append(Span(field, "trim", start, tail))
                    if start <= 4:
                        pointers.append(Span(field, "start", start, width))
                    if tail <= 4:
                        pointers.append(Span(field, "end", tail, width))
                    if width > best:
                        best = width
                        descriptions.clear()
                    for pointer in pointers:
                        descriptions.add(
                            Replacement(new[:left], pointer, new[left + width :])
                        )
    # Stable order also fixes ties when several routes paint identical words.
    yield from sorted(descriptions, key=repr)


def keys_at(words, lo, hi):
    if hi > lo:
        return (("replace", words[lo:hi]),)
    left = words[lo - 1] if lo else BOS
    right = words[hi] if hi < len(words) else EOS
    return (("insert_left", left), ("insert_right", right))


@dataclass(frozen=True)
class Edit:
    lo: int
    hi: int
    description: Replacement
    support: int
    total: int
    key: tuple


class VisualEditor:
    def __init__(self, *, full_title=False):
        self.full_title = full_title
        self.wider_title_items = 0
        self.rules = defaultdict(Counter)
        self.ranker = None

    def observe(self, page, answers):
        # A training case may license the same rule through multiple references.
        events = set()
        for answer in set(answers):
            if page.sentence == answer:
                continue
            lo, hi, new = difference(page.sentence, answer)
            if hi - lo > MAX_OLD:
                continue
            for rule in describe(page, new):
                for key in keys_at(page.sentence, lo, hi):
                    events.add((key, rule))
        if self.full_title and page.title:
            whole = Replacement((), Span("title", "trim", 0, 0), ())
            title_events = {
                (key, whole)
                for answer in set(answers)
                if answer != page.sentence
                for lo, hi in title_starts(page.sentence, answer, page.title)
                if hi - lo <= MAX_OLD
                for key in keys_at(page.sentence, lo, hi)
            }
            self.wider_title_items += bool(title_events - events)
            events.update(title_events)
        for key, rule in events:
            self.rules[key][rule] += 1

    def freeze(self):
        frozen = {}
        for key, counter in self.rules.items():
            useful = sorted(
                ((r, n) for r, n in counter.items() if n >= 2),
                key=lambda item: (-item[1], repr(item[0])),
            )
            if useful:
                frozen[key] = (sum(counter.values()), useful[:32])
        self.rules = frozen

    def candidates(self, page):
        source = page.sentence
        candidates = {source: None}
        for lo in range(len(source) + 1):
            for hi in range(lo, min(len(source), lo + MAX_OLD) + 1):
                for key in keys_at(source, lo, hi):
                    hit = self.rules.get(key)
                    if hit is None:
                        continue
                    total, rules = hit
                    for description, count in rules:
                        new = description.read(page)
                        if new is None:
                            continue
                        answer = source[:lo] + new + source[hi:]
                        if not answer or answer == source:
                            continue
                        existing = candidates.get(answer)
                        if existing is None or count > existing.support:
                            candidates[answer] = Edit(
                                lo, hi, description, count, total, key
                            )
        return candidates

    def features(self, page, answer, edit, counts):
        source = page.sentence
        base = {
            "candidates": log1p(len(counts)),
            "max_count": log1p(max(counts, default=0)),
            "source_length": log1p(len(source)),
            "title_length": log1p(len(page.title)),
        }
        if edit is None:
            return {"identity." + name: value for name, value in base.items()} | {
                "identity": 1
            }
        lo, hi, rule = edit.lo, edit.hi, edit.description
        mode = (
            "literal"
            if rule.pointer is None
            else rule.pointer.field + "." + rule.pointer.mode
        )
        surface = answer[lo : len(answer) - (len(source) - hi)]
        features = {
            "edit": 1,
            "mode." + mode: 1,
            "operation." + edit.key[0]: 1,
            "old." + str(edit.key): 1,
            "site." + mode + str(edit.key): 1,
            "count": log1p(edit.support),
            "share": edit.support / edit.total,
            "strongest": int(edit.support == max(counts)),
            "begin": int(lo == 0),
            "end": int(hi == len(source)),
            "pos": lo / max(len(source), 1),
            "removed": log1p(hi - lo),
            "inserted": log1p(len(surface)),
            "literal_size": log1p(len(rule.prefix) + len(rule.suffix)),
            "in_source": int(
                bool(surface)
                and any(
                    source[i : i + len(surface)] == surface for i in range(len(source))
                )
            ),
        }
        for offset in (-2, -1, 0, 1):
            pos = lo + offset if offset < 0 else hi + offset
            word = BOS if pos < 0 else EOS if pos >= len(source) else source[pos]
            features[f"{mode}.{offset}.{word}"] = 1
        return base | features

    def rows(self, page, candidates):
        counts = [e.support for e in candidates.values() if e]
        return [self.features(page, ans, e, counts) for ans, e in candidates.items()]

    @staticmethod
    def matrix(rows):
        return FeatureHasher(
            n_features=HASH_DIM, input_type="dict", alternate_sign=True
        ).transform(rows)

    def fit_ranker(self, samples):
        from scipy.sparse import vstack

        matrices, labels, weights = [], [], []
        batch = []
        for page, targets in samples:
            if not targets:
                continue
            candidates = self.candidates(page)
            wanted = set(targets)
            outcomes = [int(sequence in wanted) for sequence in candidates]
            positive = sum(outcomes)
            negative = len(outcomes) - positive
            # Balance pages and correct alternatives; unreachable targets remain missed.
            weights.extend(
                1 / max(positive if outcome else negative, 1) for outcome in outcomes
            )
            labels.extend(outcomes)
            batch.extend(self.rows(page, candidates))
            if len(batch) >= 4096:
                matrices.append(self.matrix(batch))
                batch.clear()
        if batch:
            matrices.append(self.matrix(batch))
        if set(labels) != {0, 1}:
            raise ValueError(
                "Both correct and incorrect training proposals are required"
            )
        matrix = vstack(matrices, format="csr")
        self.ranker = LogisticRegression(
            C=1.0, solver="liblinear", max_iter=120, random_state=0
        )
        self.ranker.fit(matrix, labels, sample_weight=weights)
        return {"ranking_proposals": len(labels), "ranking_positive": sum(labels)}

    def write(self, page):
        candidates = self.candidates(page)
        scores = self.ranker.decision_function(self.matrix(self.rows(page, candidates)))
        return tuple(candidates)[int(np.argmax(scores))], candidates

    def literal_ids(self):
        return {
            key
            for _, rules in self.rules.values()
            for rule, _ in rules
            for key in rule.prefix + rule.suffix
        }
