"""An image-addressed source pointer mixed at the level of complete notes."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log1p, log2, log

import numpy as np

from .duan_writer import CAP, EOS, ESCAPE, START, UNKNOWN, Policy

KEEP = log2(1 - ESCAPE)
LOCAL = log2(0.75)
COPY = -2.0
NO_MASS = float("-inf")


def plus(a, b):
    """Log2 of a sum of masses, including zero and very unlikely ink."""
    high, low = max(a, b), min(a, b)
    return high if low == NO_MASS else high + log1p(2.0 ** (low - high)) / log(2)


class Source:
    def __init__(self, model, lemma, palette):
        self.model = model
        self.lemma = tuple(lemma)
        if not self.lemma:
            raise ValueError("Expected a nonempty pictured source")
        self.palette = palette
        self.local = model.writer.policy(lemma)
        self.successors = defaultdict(Counter)
        for i, key in enumerate(lemma):
            for width in range(min(i, 2) + 1):
                self.successors[tuple(lemma[i - width : i])][key] += 1

    def components(self, history):
        suffix = tuple(history[-2:])
        i, j = [
            self.model.writer.index.get(k, START if k is None else UNKNOWN)
            for k in suffix
        ]
        copy_counts = next(
            self.successors[s]
            for s in (suffix, suffix[-1:], ())
            if s in self.successors
        )
        return (
            self.model.global_policy.components(i, j),
            self.local.components(i, j),
            copy_counts,
        )

    def scores(self, parts, key, palette, mode):
        g, local, counts = parts
        idx = EOS if key is None else self.model.writer.index.get(key)
        if idx is None:
            a = b = self.model.ink_logp(palette[key])
        else:
            a = KEEP + log2(Policy.discrete(g, idx))
            b = KEEP + log2(Policy.discrete(local, idx))
        if mode == "global":
            return a, a
        if mode == "no_copy":
            return a, b
        if mode != "full":
            raise ValueError("Unknown visual writer arm")
        c = counts.get(key, 0)
        return a, plus(LOCAL + b, COPY + log2(c / counts.total()) if c else NO_MASS)

    def note(self, target, palette, original_source, mode):
        gt = rt = 0.0
        wg = wr = -1.0
        history = (None, None)
        counts, bits = Counter(), Counter()
        for key in (*target, None):
            g, r = self.scores(self.components(history), key, palette, mode)
            gt += g
            rt += r
            logp = plus(wg + g, wr + r)
            wg, wr = wg + g - logp, wr + r - logp
            if key is None:
                group = "eos"
            elif key in self.model.writer.index:
                group = "seen"
            else:
                group = "unseen_visible" if key in original_source else "other_unseen"
            bits[group] += -logp
            counts[group] += 1
            history = (history[-1], key)
        previous = plus(gt, rt) - 1
        if abs(bits.total() + previous) > 1e-7 or -previous > min(-gt, -rt) + 1.0000001:
            raise ArithmeticError("Sequence mixture bound failed")
        return dict(
            counts=counts,
            bits=bits,
            global_bits=-gt,
            alternative_bits=-rt,
            total_bits=-previous,
        )

    def generate(self, mode):
        writer = self.model.writer

        @lru_cache(maxsize=64)
        def choices(history):
            parts = self.components(history)
            indices = {writer.base_best}
            policies = parts[:1] if mode == "global" else parts[:2]
            for policy in policies:
                for counts, _ in policy[1:]:
                    indices.update(counts)
            keys = {None if i == EOS else writer.keys[i] for i in indices}
            if mode == "full":
                keys.update(parts[2])
            keys = sorted(keys, key=lambda k: k or "")
            scores = np.array([self.scores(parts, k, self.palette, mode) for k in keys])
            return keys, scores[:, 0], scores[:, 1]

        gt = rt = 0.0
        history = (None, None)
        out = []
        try:
            while len(out) < CAP:
                keys, g, r = choices(history)
                scale = max(gt, rt)
                logp = np.logaddexp2(g + (gt - scale), r + (rt - scale))
                idx = int(np.argmax(logp))
                key = keys[idx]
                if key is None:
                    return out, "eos"
                out.append(key)
                gt += g[idx]
                rt += r[idx]
                history = (history[-1], key)
            return out, "cap"
        finally:
            choices.cache_clear()


class Model:
    def __init__(self, writer, spatial, remaining):
        self.writer = writer
        self.global_policy = writer.policy()
        self.spatial = spatial
        self.escape = log2(ESCAPE / remaining)
        # At least one seen-or-EOS choice exceeds the largest off-source unseen
        # tile, for every possible posterior over the two note distributions.
        if self.escape + spatial.first_ink_log_bound() >= LOCAL + KEEP - log2(
            len(writer.keys) + 1
        ):
            raise ValueError("The sparse maximum is not certified")
        self.ink_logp = lru_cache(maxsize=2048)(
            lambda blob: self.escape + spatial.log_mass(blob)
        )
