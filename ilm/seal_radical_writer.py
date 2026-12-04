"""Predict a Shuowen opening by marginalizing the radical of a pictured headword."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


VARIABLE = "\0"
SMOOTHING = 8.0


def template(radical, gloss):
    if not gloss.endswith("也") or not gloss[:-1] or not radical or VARIABLE in radical + gloss:
        raise ValueError("Expected an original radical and a nonempty opening ending in 也")
    content = gloss[:-1]
    if len(radical) == 1:
        content = content.replace(radical, VARIABLE)
    return content + "也"


class Writer:
    @classmethod
    def load(cls, directory="models/seal_radical_writer"):
        root = Path(directory)
        fit = json.loads((root / "fit.json").read_bytes())
        raw = (root / "clauses.json.gz").read_bytes()
        if sha256(raw).hexdigest() != fit["files"]["clauses.json.gz"]:
            raise ValueError("Different radical/definition training bank")
        return cls(json.loads(gzip.decompress(raw)))

    def __init__(self, entries):
        if not entries:
            raise ValueError("Empty radical/definition training bank")
        self.training = {}
        counts = Counter()
        per_radical = Counter()
        self.observed_witness = {}
        self.template_witness = {}
        for row in entries:
            rid, r, g = row["id"], row["radical"], row["gloss"]
            if rid in self.training:
                raise ValueError("Duplicate FIT address")
            t = template(r, g)
            self.training[rid] = g
            counts[t] += 1
            per_radical[r, t] += 1
            self.observed_witness.setdefault((r, t), rid)
            self.template_witness.setdefault(t, rid)
        self.radicals = tuple(sorted({r for r, _ in per_radical}))
        self.templates = tuple(sorted(counts))
        self.slotted = tuple(t for t in self.templates if VARIABLE in t)
        outputs = set(self.training.values())
        self.slot_routes = defaultdict(list)
        for r in self.radicals:
            for t in self.slotted:
                g = t.replace(VARIABLE, r)
                outputs.add(g)
                self.slot_routes[g].append((r, t))
        self.surfaces = tuple(sorted(outputs))
        self.index = {g: i for i, g in enumerate(self.surfaces)}
        self.radical_index = {r: i for i, r in enumerate(self.radicals)}
        self.observed = per_radical
        self.priors = {t: n / len(entries) for t, n in counts.items()}
        self.literal_mass = np.zeros(len(outputs), dtype=np.float64)
        for t, p in self.priors.items():
            if VARIABLE not in t:
                self.literal_mass[self.index[t]] = p
        self.slot_prior = np.array([self.priors[t] for t in self.slotted])
        self.slot_indices = np.array(
            [self.index[t.replace(VARIABLE, r)] for r in self.radicals for t in self.slotted],
            dtype=np.intp,
        )
        totals = Counter()
        rad, dest, observations = [], [], []
        for (r, t), n in sorted(per_radical.items()):
            totals[r] += n
            rad.append(self.radical_index[r])
            dest.append(self.index[t.replace(VARIABLE, r)])
            observations.append(n)
        self.denominators = np.array([totals[r] + SMOOTHING for r in self.radicals])
        self.obs_radicals = np.array(rad, dtype=np.intp)
        self.obs_destinations = np.array(dest, dtype=np.intp)
        self.obs_counts = np.array(observations, dtype=np.float64)
        marginal = Counter(self.training.values())
        self.prior = min(marginal, key=lambda g: (-marginal[g], g))
        self.prior_probability = marginal[self.prior] / len(entries)
        self.prior_witness = next(i for i, g in self.training.items() if g == self.prior)

    def vector(self, radicals):
        if radicals.keys() != self.radical_index.keys():
            raise ValueError("Eye and writer radical banks differ")
        return np.array([radicals[r] for r in self.radicals], dtype=np.float64)

    def distribution(self, q):
        """Return the unconditional mass of each completed wording in surfaces order."""
        q = np.asarray(q, dtype=np.float64)
        if (q.shape != self.denominators.shape or not np.isfinite(q).all()
                or (q < 0).any() or abs(q.sum() - 1) > 1e-8):
            raise ValueError("Expected a normalized radical distribution")
        scale = q / self.denominators
        backoff = SMOOTHING * scale
        result = backoff.sum() * self.literal_mass
        result += np.bincount(self.obs_destinations, self.obs_counts * scale[self.obs_radicals],
                              minlength=len(result))
        if self.slotted:
            result += np.bincount(self.slot_indices, np.outer(backoff, self.slot_prior).ravel(),
                                  minlength=len(result))
        return result

    def explain(self, gloss, q):
        """Return the largest contributing route and its authentic template witness."""
        routes = list(self.slot_routes.get(gloss, ()))
        if gloss in self.priors:
            routes.extend((r, gloss) for r in self.radicals)
        ranked = []
        for r, t in routes:
            i = self.radical_index[r]
            n = self.observed[r, t]
            mass = q[i] * (n + SMOOTHING * self.priors[t]) / self.denominators[i]
            ranked.append((-mass, r, t, n))
        neg, r, t, n = min(ranked)
        return {"radical": r, "template": t.replace(VARIABLE, "{部}"), "fit_count": n,
                "route_mass": float(-neg), "witness": self.observed_witness.get((r, t), self.template_witness[t])}

    def decode(self, eye):
        q = self.vector(eye["radicals"])
        mass = self.distribution(q)
        idx = int(np.argmax(mass))
        chosen = self.surfaces[idx]
        direct = Counter()
        witnesses = {}
        for row in eye["neighbors"]:
            rid, weight = row["id"], row["weight"]
            g = self.training[rid]
            direct[g] += weight
            witnesses.setdefault(g, rid)
        if not direct or abs(sum(direct.values()) - 1) > 1e-8:
            raise ValueError("Expected normalized FIT neighbour weights")
        vote = min(direct, key=lambda g: (-direct[g], g))
        nearest = eye["nearest_id"]
        return {"radical_top1": self.radicals[int(np.argmax(q))], "arms": {
            "radical": {"gloss": chosen, "probability": float(mass[idx]), **self.explain(chosen, q)},
            "direct": {"gloss": vote, "probability": direct[vote], "witness": witnesses[vote]},
            "nearest": {"gloss": self.training[nearest], "witness": nearest},
            "prior": {"gloss": self.prior, "probability": self.prior_probability, "witness": self.prior_witness},
        }}
