"""FIT-posting scorer for the frozen ordered Egyptian word reader."""

from dataclasses import dataclass
import math

import numpy as np

from ilm.tla_contextual_reader import FIELDS, decode
from ilm.tla_open_spelling import OpenReader, TOP


@dataclass
class SparseJoin:
    active: np.ndarray
    active_mass: np.ndarray
    class_mass: np.ndarray
    prior_scale: float
    posting_visits: int
    evidence: dict


def best_ids(ids, values, k):
    """IDs entering this final comparison may arrive in any order."""
    return ids[np.lexsort((ids, -values[ids]))[:k]]


class SparseOpenReader:
    """Ordered-mode PNG API. The original OpenReader state is shared read-only."""

    def __init__(self, reader):
        self.reader = reader
        self.counts, self.classes = np.unique(reader.frequency, return_inverse=True)
        self.count_priors = self.counts / reader.total
        self.tuple_order = np.argsort(-reader.frequency, kind="stable")
        self.fields = []
        for names, codes in reader.field_groups:
            # FIT occurrence counts are exact integers below 2**53.
            freq = np.bincount(codes, weights=reader.frequency).astype(np.int64)
            self.fields.append((names, codes, freq, np.argsort(-freq, kind="stable")))

    @classmethod
    def load(cls, directory):
        return cls(OpenReader.load(directory))

    def join(self, words, pos):
        """Score posted tuples and one representative of each distinct FIT count."""
        r = self.reader
        levels, neighbors = r.features(words, pos)
        groups = [*levels, neighbors]
        present = np.zeros(len(r.frequency), dtype=bool)
        visits = 0
        for keys in groups:
            for key in keys:
                ix = r.postings[key].indices
                present[ix] = True
                visits += len(ix)
        active = np.flatnonzero(present)
        local = np.empty(len(present), dtype=np.int32)
        local[active] = np.arange(len(active))
        prior = np.concatenate((r.prior[active], self.count_priors))

        def stage(previous, views, strength):
            if not views:
                return previous, 1.0
            weights = [
                math.log1p(r.total / r.postings[k].total)
                / (abs(int(k.split(":", 2)[1])) if k.startswith("c:") else 1)
                for k in views
            ]
            total_weight = math.fsum(weights)
            scales = [
                (w / total_weight) / (r.postings[k].total + strength)
                for k, w in zip(views, weights, strict=True)
            ]
            keep = strength * math.fsum(scales)
            out = previous * keep
            for key, scale in zip(views, scales, strict=True):
                posting = r.postings[key]
                out[local[posting.indices]] += scale * posting.counts
            return out, keep

        context, m = stage(prior, neighbors, 16)
        focal = prior
        retention = 1.0
        for keys in levels:
            focal, keep = stage(focal, keys, 8)
            retention *= keep
        mass = focal * np.sqrt(context / prior)
        evidence = dict(
            levels=[r.view_evidence(keys) for keys in levels],
            neighbors=r.view_evidence(neighbors),
        )
        return SparseJoin(
            active,
            mass[: len(active)],
            mass[len(active) :],
            retention * math.sqrt(m),
            visits,
            evidence,
        )

    def probabilities(self, joined):
        """Scatter once to reproduce the frozen summation tree and final rounding."""
        mass = joined.class_mass[self.classes]
        mass[joined.active] = joined.active_mass
        normalizer = mass.sum()
        return mass / normalizer, float(normalizer)

    def rank(self, joined):
        """Exact displayed ranks, including the dense reader's floating tie behavior.

        Every untouched tuple with count c has the represented class probability.
        For an untouched field label with N occurrences, sum(p_i) <= N * max_c(p_c/c).
        Outward rounding covers the frozen sequential float64 bincount. Any label
        whose bound can reach eighth place is included in the final exact comparison.
        """
        prob, z = self.probabilities(joined)
        class_prob = joined.class_mass / z
        u = np.finfo(np.float64).eps / 2
        n = len(prob)
        # For a nonnegative sum of at most n normal numbers, (1+u)^n <= 1/(1-n*u).
        # In this inventory n <= 16,384. The subtraction is exactly representable.
        if (
            np.min(class_prob) < np.finfo(float).tiny
            or self.reader.total > 2**53
            or n * u >= 1
        ):
            ratio = math.inf
        else:
            upper_rates = np.nextafter(class_prob / self.counts, math.inf)
            ratio = np.nextafter(upper_rates.max() / (1 - n * u), math.inf)

        def shortlist(freq, order, posted, exact):
            included = np.zeros(len(freq), dtype=bool)
            included[posted] = True
            quiet = order[~included[order]]
            included[quiet[:TOP]] = True
            selected = np.flatnonzero(included)
            values = exact(included)
            top = best_ids(selected, values, TOP)
            maximum = None
            extra = 0
            rest = quiet[TOP:]
            if len(rest):
                # rest is in descending prior count. Test the largest bound first.
                maximum = float(np.nextafter(ratio * float(freq[rest[0]]), math.inf))
                threshold = values[top[-1]]
                if maximum >= threshold:
                    bounds = np.nextafter(ratio * freq[rest], math.inf)
                    near = rest[bounds >= threshold]
                    included[near] = True
                    extra = len(near)
                    values = exact(included)
                    top = best_ids(np.flatnonzero(included), values, TOP)
            last_bound = None
            if extra < len(rest):
                last_bound = float(
                    np.nextafter(ratio * float(freq[rest[extra]]), math.inf)
                )
                if not last_bound < values[top[-1]]:
                    raise ArithmeticError(
                        "An omitted label could enter the reported top ranks"
                    )
            return (
                top,
                values[top],
                dict(
                    untouched=len(quiet),
                    included=int(included.sum()),
                    bound_before_expansion=maximum,
                    extra=extra,
                    omitted_upper_bound=last_bound,
                    eighth_or_last=float(values[top[-1]]),
                ),
            )

        top, _, tuple_info = shortlist(
            self.reader.frequency, self.tuple_order, joined.active, lambda _: prob
        )
        marginals, certificates = {}, {"joint": tuple_info}
        for field, (names, codes, freq, order) in zip(FIELDS, self.fields, strict=True):

            def exact(included):
                if included.all():
                    return np.bincount(codes, weights=prob, minlength=len(names))
                # Include every tuple of each candidate field label, in original
                # order, even when only one of that label's tuples hit a posting.
                take = included[codes]
                return np.bincount(
                    codes[take], weights=prob[take], minlength=len(names)
                )

            ids, masses, info = shortlist(freq, order, codes[joined.active], exact)
            marginals[field] = [
                [names[i], float(p)] for i, p in zip(ids, masses, strict=True)
            ]
            certificates[field] = info
        return prob, z, top, marginals, certificates

    def open_word(self, old, words, pos):
        r = self.reader
        joined = self.join(words, pos)
        prob, z, top, marginals, proof = self.rank(joined)
        candidates = [
            dict(
                analysis=list(r.analyses[i]),
                p=float(prob[i]),
                prior=float(r.prior[i]),
                count=int(r.frequency[i]),
                address=r.address(r.first[i]),
            )
            for i in top
        ]
        predicted = {k: group[0][0] for k, group in marginals.items()}
        record = dict(
            old,
            status="open_spelling",
            joint_map=candidates[0]["analysis"],
            predicted=predicted,
            candidates=candidates,
            candidate_count=len(prob),
            marginals=marginals,
            confidence=dict(
                joint_map=candidates[0]["p"],
                **{k: group[0][1] for k, group in marginals.items()},
            ),
            evidence=joined.evidence,
            dictionary=r.base.state["dictionary"].get(predicted["lemma_id"]),
        )
        return record, dict(
            normalizer=z,
            posting_visits=joined.posting_visits,
            posted_tuples=len(joined.active),
            frequency_classes=len(self.counts),
            retained_prior_scale=joined.prior_scale,
            rankings=proof,
        )

    def predict(self, png):
        """Drop-in equivalent of reader.predict(png, mode='ordered')."""
        result = self.reader.base.predict(png, "context")
        unknown = [
            i
            for i, row in enumerate(result["words"])
            if row["status"] == "unknown_form"
        ]
        if unknown:
            words = [loc[3] for loc in decode(png)]
            for i in unknown:
                result["words"][i], _ = self.open_word(result["words"][i], words, i)
        return dict(result, mode="ordered")
