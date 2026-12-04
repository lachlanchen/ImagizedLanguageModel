"""Score supplied complete openings without constructing the full surface vocabulary."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ilm.seal_radical_writer import SMOOTHING, VARIABLE, template


class CandidateScorer:
    def __init__(self, rows):
        self.counts = Counter(row["radical"] for row in rows)
        self.radicals = tuple(sorted(self.counts))
        self.index = {r: i for i, r in enumerate(self.radicals)}
        self.denominator = np.array([self.counts[r] + SMOOTHING for r in self.radicals])
        self.observed = defaultdict(Counter)
        self.templates = Counter()
        for row in rows:
            radical, gloss = row["radical"], row["gloss"]
            self.observed[gloss][radical] += 1
            self.templates[template(radical, gloss)] += 1
        self.n = len(rows)
        self.slotted = {t: n for t, n in self.templates.items() if VARIABLE in t}

    @classmethod
    def load(cls, directory=Path(__file__).resolve().parents[1] / "models/seal_radical_writer"):
        root = Path(directory)
        data = (root / "clauses.json.gz").read_bytes()
        if sha256(data).hexdigest() != json.loads((root / "fit.json").read_bytes())["files"]["clauses.json.gz"]:
            raise ValueError("Changed training clauses")
        return cls(json.loads(gzip.decompress(data)))

    @lru_cache(maxsize=2048)
    def conditional(self, gloss):
        if not isinstance(gloss, str) or VARIABLE in gloss:
            raise ValueError("Expected a Unicode wording")
        priors = np.full(len(self.radicals), self.templates[gloss], dtype=np.float64)
        for radical in self.radicals:
            if radical in gloss[:-1]:
                priors[self.index[radical]] += sum(
                    n for t, n in self.slotted.items() if t.replace(VARIABLE, radical) == gloss
                )
        numerator = priors * (SMOOTHING / self.n)
        for radical, count in self.observed.get(gloss, {}).items():
            numerator[self.index[radical]] += count
        result = numerator / self.denominator
        result.flags.writeable = False
        return result

    def mass(self, q, gloss):
        q = np.asarray(q, dtype=np.float64)
        if (q.shape != self.denominator.shape or not np.isfinite(q).all()
                or (q < 0).any() or abs(q.sum() - 1) > 1e-8):
            raise ValueError("Expected normalized radical probabilities in training inventory order")
        return float(q @ self.conditional(gloss))


def assignment(matrix):
    """Compare two equally likely one-to-one assignments of the supplied meanings."""
    (a, b), (c, d) = matrix
    intact, exchanged = a*d, b*c
    tie = abs(intact-exchanged) <= 1e-12 * max(intact, exchanged)
    return dict(decision=0 if tie else (1 if intact > exchanged else -1),
                intact=intact, exchanged=exchanged,
                intact_fraction=intact / (intact + exchanged) if intact + exchanged else None)
