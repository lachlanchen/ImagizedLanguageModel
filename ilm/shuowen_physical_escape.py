"""Replace the uniform escape in the fitted quotation reader with a lossless ink law."""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from ilm.shuowen_context_reader import Model as LanguageModel


DEFAULT = Path(__file__).resolve().parents[1] / "models/shuowen_physical_escape"
REGIONS = (np.arange(32)[:, None] // 8) * 4 + np.arange(32)[None, :] // 8


def events(ink):
    """Return contexts and modulo residuals for pixels 1..1023 in row-major order."""
    if not isinstance(ink, bytes) or len(ink) != 1024:
        raise ValueError("Expected the 1024 row-major ink bytes of one glyph")
    grid = np.frombuffer(ink, dtype=np.uint8).reshape(32, 32).astype(np.int32)
    # Zero-valued border neighbors are distinct from the previous scanline's end.
    padded = np.pad(grid, ((1, 0), (1, 0)))
    left, above, diagonal = padded[1:, :-1], padded[:-1, 1:], padded[:-1, :-1]
    low, high = np.minimum(left, above), np.maximum(left, above)
    prediction = np.clip(left + above - diagonal, low, high)
    gradient_bin = np.minimum(3, np.abs(left - above) // 32)
    contexts = ((REGIONS * 4 + left // 64) * 4 + above // 64) * 4 + gradient_bin
    return contexts.ravel()[1:], ((grid - prediction) % 256).ravel()[1:]


def residual_costs(local, pooled):
    if local.shape != (1024, 256) or pooled.shape != (256,):
        raise ValueError("Wrong residual histogram geometry")
    if np.any(local < 0) or not np.array_equal(pooled, local.sum(axis=0, dtype=np.int64)):
        raise ValueError("Inconsistent residual histograms")
    global_law = (pooled.astype(np.float64) + 0.5) / (pooled.sum() + 128)
    return -np.log2((local + 16 * global_law) / (local.sum(axis=1, keepdims=True) + 16))


def image_cost(costs, ink):
    context, residual = events(ink)
    return math.fsum(costs[context, residual]) + 8


def mixture_bits(empirical, image_bits):
    if not empirical:
        return 10 + image_bits
    return float(10 - np.logaddexp2(math.log2(1023 * empirical), -image_bits))


def slot_mode(empirical, image_bits):
    """Compare the complete bank, preserving image preferences below float underflow."""
    largest = float(np.max(empirical))
    tied = np.flatnonzero(empirical == largest)
    winner = int(tied[np.argmin(image_bits[tied])])
    # A lower empirical mass cannot recover a deficit greater than its whole
    # image component. Compare to the best empirical term in log space first.
    deficits = 1023 * (largest - empirical)
    candidates = np.flatnonzero(deficits > 0)
    candidates = candidates[-image_bits[candidates] >= np.log2(deficits[candidates])]
    for idx in candidates:
        p, q = float(empirical[idx]), float(empirical[winner])
        b, c = float(image_bits[idx]), float(image_bits[winner])
        if p == q:
            better, tie = b < c, b == c
        elif b == c:
            better, tie = p > q, False
        elif (p > q) == (b < c):
            better, tie = p > q, False
        else:
            log_em = math.log2(1023 * abs(p - q))
            log_im = -min(b, c) + math.log2(-math.expm1(-abs(b - c)*math.log(2)))
            better = log_em > log_im if p > q else log_em < log_im
            tie = log_em == log_im
        if better or (tie and idx < winner):
            winner = int(idx)
    return winner


def longer_wins(short, long, lengths, empirical, prior_bits):
    """Cancel the shared prefix, retaining positive image mass on exact empirical ties."""
    def numerator(n):
        return lengths.get(n, 0) + Fraction(1, 2**n)

    threshold = numerator(short) / numerator(long)
    base = Fraction(1)
    log_relative_excess = -math.inf
    for i in range(short, long):
        j = min(i, 3)
        p = float(empirical[j])
        base *= Fraction.from_float(p) * Fraction(1023, 1024)
        # Product of (1 + escape/empirical), with the leading 1 removed.
        log_ratio = -prior_bits[j] - math.log2(1023 * p)
        log_relative_excess = np.logaddexp2(log_relative_excess,
                                            log_ratio + np.logaddexp2(0., log_relative_excess))
    if base >= threshold:
        return True
    gap = threshold / base - 1
    log_gap = math.log2(gap.numerator) - math.log2(gap.denominator)
    return log_relative_excess > log_gap


class Model:
    def __init__(self, original, local_counts, global_counts, fitted_image_bits):
        self.original = original
        self.residual_bits = residual_costs(local_counts, global_counts)
        self.fitted_image_bits = np.asarray(fitted_image_bits)
        if (self.fitted_image_bits.shape != (len(original.keys),)
                or not np.isfinite(self.fitted_image_bits).all() or np.any(self.fitted_image_bits < 8)):
            raise ValueError("Invalid image costs for the fitted alphabet")
        if len(original.keys) >= 1023 * 256:
            raise ValueError("Alphabet exceeds the registered fitted-mode bound")

    @classmethod
    def load(cls, directory=DEFAULT):
        directory = Path(directory)
        fit = json.loads((directory/"fit.json").read_bytes())
        if sha256((directory/"prior.npz").read_bytes()).hexdigest() != fit["files"]["prior.npz"]:
            raise ValueError("Changed physical prior")
        language = DEFAULT.parent / "shuowen_context_reader"
        if sha256((language/"fit.json").read_bytes()).hexdigest() != fit["bindings"]["models/shuowen_context_reader/fit.json"]:
            raise ValueError("Changed language fit")
        original = LanguageModel.load(language)
        order_sha256 = sha256("\n".join(original.keys).encode("ascii")).hexdigest()
        if order_sha256 != fit["key_order_sha256"]:
            raise ValueError("Different fitted tile order")
        with np.load(directory/"prior.npz", allow_pickle=False) as state:
            return cls(original, **state)

    def image_bits(self, ink):
        return image_cost(self.residual_bits, ink)

    def score_details(self, state, tiles):
        law = self.original._empirical(state)
        prior, empirical, glyph_bits = [], [], []
        for pos, ink in enumerate(tiles):
            if not isinstance(ink, bytes) or len(ink) != 1024:
                raise ValueError("Each candidate cell must contain all 1024 actual ink bytes")
            key = sha256(ink).hexdigest()
            idx = self.original.index.get(key)
            if idx is not None and self.original.ink.palette[key] != ink:
                raise ValueError("Physical tile digest collision")
            p = float(law[min(pos, 3), idx]) if idx is not None else 0.
            b = self.image_bits(ink) if idx is None else float(self.fitted_image_bits[idx])
            prior.append(b)
            empirical.append(p)
            glyph_bits.append(mixture_bits(p, b))
        length_bits = self.original._length_bits(len(prior))
        return dict(bits=math.fsum([length_bits,*glyph_bits]), length_bits=length_bits,
                    glyph_bits=glyph_bits, image_bits=prior, empirical=empirical)

    def score(self, state, tiles):
        return self.score_details(state, tiles)["bits"]

    def free(self, state):
        law = self.original._empirical(state)
        indices = [slot_mode(row, self.fitted_image_bits) for row in law]
        empirical = [row[i] for row, i in zip(law, indices)]
        priors = self.fitted_image_bits[indices]
        costs = [mixture_bits(p, b) for p, b in zip(empirical, priors)]
        n = 1
        for candidate in range(2, max(self.original.lengths) + 1):
            if longer_wins(n, candidate, self.original.lengths, empirical, priors):
                n = candidate
        slots = [min(i, 3) for i in range(n)]
        keys = [self.original.keys[indices[j]] for j in slots]
        gloss = "".join(self.original.printed[indices[j]] for j in slots) + "也"
        return dict(gloss=gloss, png=self.original.ink.render(gloss), body_keys=keys, stop="complete",
                    bits=math.fsum([self.original._length_bits(n), *(costs[j] for j in slots)]))
