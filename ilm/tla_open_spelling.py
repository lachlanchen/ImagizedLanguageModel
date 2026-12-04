"""Read unseen pictured Egyptian words using full-support smoothed sign-run counts."""

from collections import Counter
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from ilm.tla_contextual_reader import (
    Reader,
    FIELDS,
    decode,
    file_sha,
    form_key,
)

ROOT = Path(__file__).resolve().parents[1]
MODES = ("ordered", "nearest", "bag", "context_only", "frequency", "abstain")
OFFSETS = (-2, -1, 1, 2)
MAX_LABELS = 16384
TOP = 8


def run_keys(word, width):
    return sorted(
        {"r:" + ",".join(word[i : i + width]) for i in range(len(word) - width + 1)}
    )


def neighbor_keys(forms, position):
    return [
        f"c:{d}:{forms[position+d]}" for d in OFFSETS if 0 <= position + d < len(forms)
    ]


def build(lines, base):
    """Single FIT pass; label witnesses and view histograms use the same occurrence address."""
    analyses = sorted(map(tuple, base.state["analyses"]))
    if not 0 < len(analyses) <= MAX_LABELS:
        raise ValueError("FIT tuple count outside registered maximum")
    ids = {a: i for i, a in enumerate(analyses)}
    frequency = [0] * len(ids)
    first = [None] * len(ids)
    addresses = []
    postings = {}
    spellings = {}
    for line in lines:
        located = decode(line.png)
        forms = [form_key(word) for _, _, _, word in located]
        for i, ((slot, start, end, word), w) in enumerate(
            zip(located, line.words, strict=True)
        ):
            if (slot, start, end, word, forms[i]) != (
                w.word,
                w.start,
                w.end,
                tuple(w.keys),
                w.form_sha256,
            ):
                raise ValueError("Wrong native focal address")
            if forms[i] not in spellings:
                spellings[forms[i]] = word
            elif spellings[forms[i]] != word:
                raise ValueError("Spelling digest collision")
            label = ids[tuple(getattr(w, k) for k in FIELDS)]
            address = len(addresses)
            addresses.append(
                [line.id, line.component, w.id, i, slot, start, end, forms[i]]
            )
            frequency[label] += 1
            if first[label] is None:
                first[label] = address
            views = neighbor_keys(forms, i)
            for width in range(1, 5):
                views.extend(run_keys(word, width))
            for key in views:
                if key not in postings:
                    postings[key] = [address, Counter()]
                postings[key][1][label] += 1
    original = {
        tuple(a): base.state["frequencies"][str(i)]
        for i, a in enumerate(base.state["analyses"])
    }
    if original != dict(zip(analyses, frequency)) or set(spellings) != set(
        base.state["forms"]
    ):
        raise ValueError("Original FIT labels or forms disagree")
    return dict(
        analyses=analyses,
        frequency=frequency,
        first=first,
        addresses=addresses,
        spellings=spellings,
        postings=postings,
    )


@dataclass(slots=True)
class Posting:
    indices: np.ndarray
    counts: np.ndarray
    total: int
    address: int


def posting(addr, counts):
    items = sorted((int(i), v) for i, v in counts.items())
    iv, cv = zip(*items)
    return Posting(
        np.asarray(iv, dtype=np.int32), np.asarray(cv, dtype=np.int32), sum(cv), addr
    )


class OpenReader:
    def __init__(self, state, base):
        self.base = base
        self.analyses = list(map(tuple, state["analyses"]))
        self.frequency = np.array(state["frequency"], dtype=np.int64)
        self.total = int(self.frequency.sum())
        self.prior = self.frequency / self.total
        self.first = state["first"]
        self.addresses = state["addresses"]
        self.postings = {
            k: posting(addr, cts) for k, (addr, cts) in state["postings"].items()
        }
        self.spellings = {f: tuple(w) for f, w in state["spellings"].items()}
        self.form_order = sorted(self.spellings)
        signs = sorted({k for word in self.spellings.values() for k in word})
        self.sign_ids = {k: i for i, k in enumerate(signs)}
        self.form_sequences = [
            tuple(self.sign_ids[k] for k in self.spellings[f]) for f in self.form_order
        ]
        label_indices = {a: i for i, a in enumerate(self.analyses)}
        self.old_to_new = [label_indices[tuple(a)] for a in base.state["analyses"]]
        self.field_groups = []
        for i in range(len(FIELDS)):
            names = sorted({a[i] for a in self.analyses})
            codes = {name: j for j, name in enumerate(names)}
            self.field_groups.append(
                (names, np.array([codes[a[i]] for a in self.analyses], dtype=np.int32))
            )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        receipt = json.loads((directory / "fit.json").read_bytes())
        path = directory / "counts.json.gz"
        if file_sha(path) != receipt["files"][path.name]:
            raise ValueError("Changed open-spelling model")
        base_dir = directory.parent / "tla_contextual_reader"
        if not base_dir.is_dir():
            base_dir = ROOT / "models/tla_contextual_reader"
        for k in ("fit.json", "reader.json.gz"):
            if (
                file_sha(base_dir / k)
                != receipt["bindings"]["models/tla_contextual_reader/" + k]
            ):
                raise ValueError("Changed original reader " + k)
        base = Reader.load(base_dir)
        with gzip.open(path, "rb") as f:
            return cls(json.load(f), base)

    def address(self, i):
        values = self.addresses[i]
        names = (
            "id",
            "component",
            "occurrence_id",
            "position",
            "word",
            "start",
            "end",
            "form_sha256",
        )
        return dict(zip(names, values, strict=True))

    def features(self, words, pos):
        levels = [
            [k for k in run_keys(words[pos], d) if k in self.postings]
            for d in range(1, 5)
        ]
        neighbors = []
        for d in OFFSETS:
            if 0 <= pos + d < len(words):
                k = f"c:{d}:{form_key(words[pos+d])}"
                if k in self.postings:
                    neighbors.append(k)
        return levels, neighbors

    def smooth(self, previous, views, strength):
        if not views:
            return previous
        weights = [
            math.log1p(self.total / self.postings[k].total)
            / (abs(int(k.split(":", 2)[1])) if k.startswith("c:") else 1)
            for k in views
        ]
        weight_sum = math.fsum(weights)
        scales = [
            (w / weight_sum) / (self.postings[k].total + strength)
            for k, w in zip(views, weights)
        ]
        result = previous * (strength * math.fsum(scales))
        for k, s in zip(views, scales, strict=True):
            p = self.postings[k]
            result[p.indices] += s * p.counts
        return result

    def nearest(self, word):
        unknown = {}
        query = tuple(
            self.sign_ids[k]
            if k in self.sign_ids
            else unknown.setdefault(k, len(self.sign_ids) + len(unknown))
            for k in word
        )
        distances = process.cdist(
            [query],
            self.form_sequences,
            scorer=Levenshtein.distance,
            workers=1,
            dtype=np.int32,
        )[0]
        minimum = int(distances.min())
        tied = np.flatnonzero(distances == minimum)
        scores = 8 * self.prior
        first_address = None
        for index in tied:
            form = self.form_order[index]
            for old, (count, addr) in self.base.state["forms"][form].items():
                scores[self.old_to_new[int(old)]] += count
                if first_address is None:
                    first_address = dict(addr, form_sha256=form)
        return scores / scores.sum(), dict(
            distance=minimum, tied_forms=len(tied), witness=first_address
        )

    def view_evidence(self, views):
        return [
            dict(
                key=k,
                count=self.postings[k].total,
                address=self.address(self.postings[k].address),
            )
            for k in views
        ]

    def distributions(self, words, pos, modes=("ordered",)):
        """Exhaustive FIT-tuple probabilities before the known-form interface gate."""
        modes = set(modes)
        found = {}
        if "frequency" in modes:
            found["frequency"] = (self.prior, {})
        if "nearest" in modes:
            prob, detail = self.nearest(words[pos])
            found["nearest"] = (prob, dict(nearest=detail))
        if not modes & {"ordered", "bag", "context_only"}:
            return found
        levels, neighbors = self.features(words, pos)
        context = self.smooth(self.prior, neighbors, 16)
        factor = np.sqrt(context / self.prior)
        context_trace = self.view_evidence(neighbors)

        def combined(focal):
            unnormalized = focal * factor
            return unnormalized / unnormalized.sum()

        if "context_only" in modes:
            found["context_only"] = (
                combined(self.prior),
                dict(neighbors=context_trace),
            )
        if not modes & {"ordered", "bag"}:
            return found
        p = self.smooth(self.prior, levels[0], 8)
        if "bag" in modes:
            found["bag"] = (
                combined(p),
                dict(levels=[self.view_evidence(levels[0])], neighbors=context_trace),
            )
        if "ordered" in modes:
            for keys in levels[1:]:
                p = self.smooth(p, keys, 8)
            found["ordered"] = (
                combined(p),
                dict(
                    levels=[self.view_evidence(v) for v in levels],
                    neighbors=context_trace,
                ),
            )
        return found

    def record(self, old, probs, evidence):
        # Labels and field values are in lexical order. Stable sorting gives
        # deterministic winners on exact ties without dropping unprinted mass.
        top = np.argsort(-probs, kind="stable")[:TOP]
        marginals = {}
        for field, (names, groups) in zip(FIELDS, self.field_groups, strict=True):
            mass = np.bincount(groups, weights=probs, minlength=len(names))
            best = np.argsort(-mass, kind="stable")[:TOP]
            marginals[field] = [[names[i], float(mass[i])] for i in best]
        predicted = {k: v[0][0] for k, v in marginals.items()}
        candidates = [
            dict(
                analysis=list(self.analyses[i]),
                p=float(probs[i]),
                prior=float(self.prior[i]),
                count=int(self.frequency[i]),
                address=self.address(self.first[i]),
            )
            for i in top
        ]
        return dict(
            old,
            status="open_spelling",
            joint_map=candidates[0]["analysis"],
            predicted=predicted,
            candidates=candidates,
            candidate_count=len(probs),
            marginals=marginals,
            confidence=dict(
                joint_map=candidates[0]["p"],
                **{k: v[0][1] for k, v in marginals.items()},
            ),
            evidence=evidence,
            dictionary=self.base.state["dictionary"].get(predicted["lemma_id"]),
        )

    def _predict(self, png, modes):
        original = self.base.predict(png, "context")
        unknown = [
            i for i, r in enumerate(original["words"]) if r["status"] == "unknown_form"
        ]
        outputs = {
            m: dict(original, mode=m, words=original["words"].copy()) for m in modes
        }
        active = [m for m in modes if m != "abstain"]
        if active and unknown:
            words = [loc[3] for loc in decode(png)]
            for pos in unknown:
                for mode, (prob, evidence) in self.distributions(
                    words, pos, active
                ).items():
                    outputs[mode]["words"][pos] = self.record(
                        original["words"][pos], prob, evidence
                    )
        return outputs

    def predict(self, png, mode="ordered"):
        if mode not in MODES:
            raise ValueError("Unknown open-spelling mode")
        return self._predict(png, (mode,))[mode]

    def predict_all(self, png):
        return self._predict(png, MODES)
