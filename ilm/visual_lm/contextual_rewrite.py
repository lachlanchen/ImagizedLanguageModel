"""Apply a learned optical gate to the frozen longest-match phrase editor."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .natural_reason import CELL, picture
from .optical_rewrite import OpticalRewrite, optical_words


@lru_cache(maxsize=8192)
def ink_hash(run):
    return sha256(run).hexdigest()


def phrase_key(phrase):
    return ".".join(ink_hash(word) for word in phrase)


def matches(words, rules, *, scannable):
    """Enumerate every occurrence, or only the old editor's disjoint schedule."""
    start = 0
    while start < len(words):
        step = 1
        for length in range(min(4, len(words) - start), 0, -1):
            phrase = tuple(words[start:start + length])
            if phrase in rules:
                yield start, phrase
                if scannable:
                    step = length
                    break
        start += step


def features(arm, words, start, phrase):
    rule = "r=" + phrase_key(phrase)
    if arm == "rule":
        return [rule]
    if arm != "context":
        raise ValueError(f"Unknown gate {arm!r}")
    end = start + len(phrase)
    neighbors = []
    for slot, i in (("L2", start - 2), ("L1", start - 1), ("R1", end), ("R2", end + 1)):
        if i < 0 or i >= len(words):
            neighbors.append(f"{slot}:edge={'BOS' if i < 0 else 'EOS'}")
        else:
            w = words[i]
            neighbors.extend((f"{slot}:word={ink_hash(w)}",
                              f"{slot}:first={ink_hash(w[:CELL**2])}",
                              f"{slot}:last={ink_hash(w[-CELL**2:])}"))
    return [rule, *neighbors, *(rule + "|" + n for n in neighbors)]


def sparse_rows(rows, vocabulary):
    """Binary indicators, in fixed column order for identical batched and single-row scores."""
    indices, pointers = [], [0]
    for names in rows:
        indices.extend(sorted(vocabulary[n] for n in names if n in vocabulary))
        pointers.append(len(indices))
    return csr_matrix((np.ones(len(indices)), indices, pointers),
                      shape=(len(pointers) - 1, len(vocabulary)))


class ContextualRewrite:
    def __init__(self, rules_path, model_directory, arm):
        if arm not in ("rule", "context"):
            raise ValueError(f"Unknown gate {arm!r}")
        rules_path = Path(rules_path)
        self.rules = OpticalRewrite(rules_path).rules
        self.arm = arm
        with np.load(Path(model_directory) / f"{arm}.npz", allow_pickle=False) as state:
            if (str(state["arm"]) != arm or int(state["schema"]) != 1
                    or str(state["rules_sha256"]) != sha256(rules_path.read_bytes()).hexdigest()):
                raise ValueError("Gate is incompatible with the supplied optical rules")
            self.names = state["features"].tolist()
            self.coef = state["coef"]
            self.intercept = float(state["intercept"])
            self.threshold = float(state["threshold"])
        self.vocabulary = {n: i for i, n in enumerate(self.names)}
        if (not self.names or len(self.vocabulary) != len(self.names)
                or self.coef.shape != (len(self.names),)
                or not np.isfinite(self.coef).all()
                or not np.isfinite([self.intercept, self.threshold]).all()):
            raise ValueError("Invalid gate weights or vocabulary")

    def score(self, rows):
        return sparse_rows(rows, self.vocabulary) @ self.coef + self.intercept

    def rewrite(self, image):
        words = optical_words(image)
        schedule = list(matches(words, self.rules, scannable=True))
        logits = self.score(features(self.arm, words, i, p) for i, p in schedule)
        output, edits, cursor = [], [], 0
        for (start, phrase), logit in zip(schedule, logits, strict=True):
            if logit >= self.threshold:
                output.extend(words[cursor:start])
                replacement = self.rules[phrase]
                output.extend(replacement)
                cursor = start + len(phrase)
                edits.append((start, len(phrase), len(replacement)))
        if not edits:
            return image.copy(), edits
        output.extend(words[cursor:])
        return picture(output), edits
