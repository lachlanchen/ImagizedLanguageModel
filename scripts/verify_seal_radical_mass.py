"""Independent exact arithmetic for radical-conditioned Shuowen opening texts."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import lcm


SLOT = "\0"


def template(radical, text):
    if SLOT in text or SLOT in radical or not radical or len(text) < 2 or not text.endswith("也"):
        raise ValueError("Expected a radical and an authentic opening ending in 也")
    body = text[:-1]
    return (body.replace(radical, SLOT) if len(radical) == 1 else body) + "也"


@dataclass
class Bank:
    counts: dict
    totals: dict
    prior: Counter
    literals: tuple
    variable: tuple
    size: int

    @classmethod
    def from_rows(cls, rows):
        counts = defaultdict(Counter)
        prior = Counter()
        for row in rows:
            radical = row["radical"]
            t = template(radical, row["gloss"])
            counts[radical][t] += 1
            prior[t] += 1
        if not prior:
            raise ValueError("Empty FIT bank")
        literals = sorted((t for t in prior if SLOT not in t), key=lambda t: (-prior[t], t.encode()))
        return cls(dict(counts), {r: c.total() for r, c in counts.items()}, prior, tuple(literals),
                   tuple(t for t in prior if SLOT in t), prior.total())


def positive_weights(bank, weights):
    unknown = weights.keys() - bank.counts.keys()
    if unknown:
        raise ValueError("Unknown radical in input")
    positive = {}
    for radical, weight in weights.items():
        value = Fraction(weight)
        if value < 0:
            raise ValueError("Negative radical mass")
        if value > 0:
            positive[radical] = value
    if not positive:
        raise ValueError("Zero total radical mass")
    return positive


def enumerate_routes(bank, weights):
    """Treat each positive radical/template pair as a distinct route."""
    q = positive_weights(bank, weights)
    total_q = sum(q.values())
    units = {r: w / (total_q * (bank.totals[r] + 8) * bank.size) for r, w in q.items()}
    denominator = lcm(*(w.denominator for w in units.values()))
    masses = Counter()
    for radical, unit in units.items():
        scale = int(unit * denominator)
        counts = bank.counts[radical]
        for t, prior_count in bank.prior.items():
            rendered = radical.join(t.split(SLOT))
            masses[rendered] += scale * (bank.size * counts[t] + 8 * prior_count)
    return masses, denominator


@dataclass
class SparseMass:
    bank: Bank
    correction: Counter
    beta: int
    denominator: int

    def numerator(self, text):
        literal = self.bank.prior[text] if SLOT not in text else 0
        return self.beta * literal + self.correction[text]

    def expanded(self):
        masses = self.correction.copy()
        for t in self.bank.literals:
            masses[t] += self.beta * self.bank.prior[t]
        return masses

    def modes(self):
        # Corrections touch observed bindings and every variable-prior binding.
        # All remaining masses are a strictly positive common factor times a count.
        candidates = list(self.correction)
        largest_untouched = None
        for t in self.bank.literals:
            n = self.bank.prior[t]
            if largest_untouched is not None and n < largest_untouched:
                break
            if t not in self.correction:
                largest_untouched = n
                candidates.append(t)
        scored = [(self.numerator(t), t) for t in candidates]
        top = max(mass for mass, _ in scored)
        return sorted((t for mass, t in scored if mass == top), key=str.encode)


def sparse_mass(bank, weights):
    """Accumulate observed counts and variable priors, defer the literal priors."""
    q = positive_weights(bank, weights)
    q_unit = lcm(*(w.denominator for w in q.values()))
    integers = {r: int(w * q_unit) for r, w in q.items()}
    smoothing_unit = lcm(*(bank.totals[r] + 8 for r in q))
    denominator = sum(integers.values()) * smoothing_unit * bank.size
    correction = Counter()
    beta = 0
    for radical, w in integers.items():
        factor = w * (smoothing_unit // (bank.totals[radical] + 8))
        beta += 8 * factor
        for t, count in bank.counts[radical].items():
            correction[t.replace(SLOT, radical)] += factor * count * bank.size
        for t in bank.variable:
            correction[t.replace(SLOT, radical)] += 8 * factor * bank.prior[t]
    return SparseMass(bank, correction, beta, denominator)
