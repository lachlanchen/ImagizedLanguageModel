"""Native seal and masked-quotation reader with an open glyph probability law."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ilm.seal_gloss_ink import CELL, Ink, NEGATIVE
from ilm.seal_radical_posterior import Eye, MODELS


DEFAULT = MODELS / "shuowen_context_reader"
MODES = ("ordered", "bag", "image", "exchanged", "context")
MASK = bytes([128]) * CELL**2
TAIL_BITS = 8202
LOG_EMPIRICAL_WEIGHT = math.log2(1023 / 1024)


def context_cells(png):
    if png is None:
        return []
    with Image.open(BytesIO(png)) as image:
        if image.format != "PNG" or image.mode != "L" or image.height != CELL or image.width % CELL:
            raise ValueError("Expected one grayscale row of 32-pixel cells")
        cells = []
        for x in range(0, image.width, CELL):
            ink = image.crop((x, 0, x + CELL, CELL)).tobytes().translate(NEGATIVE)
            cells.append(None if ink == MASK else sha256(ink).hexdigest())
    if cells.count(None) != 1:
        raise ValueError("Expected exactly one physical mask")
    return cells


def cue_features(cells):
    if cells:
        mask = cells.index(None)
        for i, key in enumerate(cells):
            if i != mask:
                offset = max(-4, min(4, i - mask))
                yield key, f"{offset}/{key}"


def build_counts(entries, usages, ink):
    """Use one observation per original position, with FIT IDs retained for the join."""
    length_counts = Counter()
    radical_counts = defaultdict(lambda: [Counter() for _ in range(4)])
    feature_counts = defaultdict(lambda: [Counter() for _ in range(4)])
    readings = defaultdict(set)
    bank = {}
    for row in entries:
        rid, radical, gloss = row["id"], row["radical"], row["gloss"]
        if rid in bank or not radical or not gloss.endswith("也") or len(gloss) < 2:
            raise ValueError("Invalid inherited FIT entry")
        body = []
        for char in gloss[:-1]:
            key = ink.keys[char]
            body.append(key)
            readings[key].add(char)
        bank[rid] = (radical, gloss, body)
        length_counts[len(body)] += 1
        for i, key in enumerate(body):
            radical_counts[radical][min(i, 3)][key] += 1

    seen = set()
    source_features = Counter()
    for row in usages:
        rid = row["id"]
        radical, gloss, body = bank[rid]
        if (radical, gloss) != (row["radical"], row["gloss"]) or rid in seen:
            raise ValueError("Inconsistent or repeated quotation address")
        seen.add(rid)
        features = list(cue_features(context_cells(row["context_png"])))
        source_features["quotes"] += 1
        source_features["missing_quotes"] += int(row["context_png"] is None)
        source_features["visible_occurrences"] += len(features)
        for bag, ordered in features:
            for i, key in enumerate(body):
                j = min(i, 3)
                feature_counts[bag][j][key] += 1
                feature_counts[ordered][j][key] += 1
    if not length_counts or not readings:
        raise ValueError("Empty opening inventory")
    return dict(lengths=sorted(length_counts.items()), readings={k: sorted(v) for k, v in readings.items()},
                radicals=dict(radical_counts), features=dict(feature_counts), quote_counts=dict(source_features))


class Model:
    def __init__(self, counts, ink, eye):
        self.ink, self.eye = ink, eye
        self.lengths = dict(counts["lengths"])
        self.n = sum(self.lengths.values())
        self.keys = sorted(counts["readings"])
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.printed = [min(counts["readings"][k]) for k in self.keys]
        if any(ink.keys[c] != k for c, k in zip(self.printed, self.keys)):
            raise ValueError("Model and target painter disagree")
        self.radicals = sorted(counts["radicals"])
        if self.radicals != list(eye.radicals):
            raise ValueError("Model and optical radical order disagree")
        k = len(self.keys)
        global_counts = np.zeros((4, k), dtype=np.float64)
        denominators = np.full((len(self.radicals), 4), 8., dtype=np.float64)
        routes, destinations, weights = [], [], []
        for r, radical in enumerate(self.radicals):
            for pos, observations in enumerate(counts["radicals"][radical]):
                for key, n in observations.items():
                    idx = self.index[key]
                    global_counts[pos, idx] += n
                    denominators[r, pos] += n
                    routes.append(r * 4 + pos)
                    destinations.append(pos * k + idx)
                    weights.append(n)
        pooled = global_counts.sum(axis=0)
        for row in global_counts:
            if not row.any():
                row[:] = pooled
            row /= row.sum()
        self.global_law = global_counts
        self.smoothing = 8 / denominators
        self.radical_index = np.array(routes, dtype=np.intp) // 4
        self.destinations = np.array(destinations, dtype=np.intp)
        self.weights = np.array(weights) / denominators.ravel()[routes]
        self.features_by_key = {}
        for key, buckets in counts["features"].items():
            indices, counts_by_slot, totals = [], [], []
            for pos, observations in enumerate(buckets):
                indices.extend(pos*k + self.index[t] for t in observations)
                counts_by_slot.extend(observations.values())
                totals.append(sum(observations.values()) + 4)
            indices = np.array(indices, dtype=np.intp)
            totals = np.array(totals)
            self.features_by_key[key] = (indices, np.array(counts_by_slot) / totals[indices // k], 4 / totals)

    @classmethod
    def load(cls, directory=DEFAULT):
        directory = Path(directory)
        meta = json.loads((directory / "fit.json").read_bytes())
        raw = (directory / "counts.json.gz").read_bytes()
        if sha256(raw).hexdigest() != meta["files"]["counts.json.gz"]:
            raise ValueError("Changed language counts")
        eye_path = MODELS / "seal_radical_eye"
        expected = meta["bindings"]["models/seal_radical_eye/fit.json"]
        if sha256((eye_path / "fit.json").read_bytes()).hexdigest() != expected:
            raise ValueError("Changed optical estimator")
        ink = Ink.load(expected_sha256=meta["bindings"]["models/seal_gloss_ink/manifest.json"])
        return cls(json.loads(gzip.decompress(raw)), ink, Eye.load(eye_path))

    def features(self, jpeg, context_png, mode="ordered"):
        if mode not in MODES:
            raise ValueError(f"Unknown reader mode {mode!r}")
        q, status = None, "unused"
        if mode != "context":
            result = self.eye.predict(jpeg)
            q = [result["radicals"][r] for r in self.radicals]
            status = "ok" if result["nearest_id"] is not None else "blank"
        cells = context_cells(context_png) if mode != "image" else []
        context_status = "unused" if mode == "image" else ("ok" if cells else "missing")
        return dict(mode=mode, q=q, context_keys=cells, source_status=status, context_status=context_status)

    def _empirical(self, state):
        mode = state["mode"]
        if mode not in MODES:
            raise ValueError("Unknown mode in saved state")
        base = self.global_law
        if mode != "context":
            q = np.asarray(state["q"], dtype=np.float64)
            if q.shape != (len(self.radicals),) or np.any(q < 0) or not abs(q.sum() - 1) < 1e-10:
                raise ValueError("Invalid saved radical distribution")
            observed = np.bincount(self.destinations, self.weights * q[self.radical_index], minlength=base.size)
            base = observed.reshape(base.shape) + (q @ self.smoothing)[:, None] * base
        if mode == "image":
            return base
        features = Counter()
        for bag, ordered in cue_features(state["context_keys"]):
            features[bag] += 1
            if mode != "bag":
                features[ordered] += 1
        total = sum(features.values())
        if not total:
            return base
        backoff = np.zeros(4)
        observed = np.zeros(base.size)
        for key, repetitions in sorted(features.items()):
            entry = self.features_by_key.get(key)
            if entry is None:
                backoff += repetitions
            else:
                indices, weights, smooth = entry
                observed[indices] += repetitions * weights
                backoff += repetitions * smooth
        return (observed.reshape(base.shape) + backoff[:, None] * base) / total

    def _length_bits(self, n):
        if n < 1:
            return math.inf
        count = self.lengths.get(n, 0)
        log_numerator = np.logaddexp2(math.log2(count), -n) if count else -n
        return float(math.log2(self.n + 1) - log_numerator)

    @staticmethod
    def _glyph_bits(empirical):
        if empirical == 0:
            return float(TAIL_BITS)
        return float(-np.logaddexp2(LOG_EMPIRICAL_WEIGHT + math.log2(empirical), -TAIL_BITS))

    def score_details(self, state, body_keys):
        law = self._empirical(state)
        glyph_bits = []
        for pos, key in enumerate(body_keys):
            if isinstance(key, bytes) and len(key) == CELL**2:
                key = sha256(key).hexdigest()
            if not isinstance(key, str) or len(key) != 64 or bytes.fromhex(key).hex() != key:
                raise ValueError("Expected native ink bytes or their lowercase SHA-256")
            idx = self.index.get(key)
            mass = 0. if idx is None else law[min(pos, 3), idx]
            glyph_bits.append(self._glyph_bits(mass))
        length_bits = self._length_bits(len(glyph_bits))
        return dict(bits=math.fsum([length_bits, *glyph_bits]), length_bits=length_bits, glyph_bits=glyph_bits)

    def score(self, state, body_keys):
        return self.score_details(state, body_keys)["bits"]

    def free(self, state):
        law = self._empirical(state)
        indices = law.argmax(axis=1)
        costs = [self._glyph_bits(law[j, i]) for j, i in enumerate(indices)]

        def bits(n):
            return math.fsum([self._length_bits(n), *(costs[min(i, 3)] for i in range(n))])

        n = min(range(1, max(self.lengths) + 1), key=bits)
        winner = [indices[min(i, 3)] for i in range(n)]
        gloss = "".join(self.printed[i] for i in winner) + "也"
        return dict(body_keys=[self.keys[i] for i in winner], bits=bits(n),
                    gloss=gloss, png=self.ink.render(gloss), stop="complete")
