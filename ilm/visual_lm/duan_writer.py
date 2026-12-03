"""Train-only count distributions for an autonomous pictured Duan commentary writer."""

from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import math

import numpy as np

EOS, START, UNKNOWN = -1, -2, -3
ESCAPE = 1 / 1024
CELLS = 1024
CAP = 256


def count_notes(notes):
    tables = defaultdict(Counter)
    for note in notes:
        a, b = START, START
        for c in (*note, EOS):
            for ctx in ((), (b,), (a, b)):
                tables[ctx][c] += 1
            a, b = b, c
    return dict(tables)


def features(lemma):
    return (Counter(lemma), Counter(zip(lemma, lemma[1:])))


class GlyphWriter:
    def __init__(self, links, palette):
        """One (lemma-tile-digests, note-tile-digests) pair per training link."""
        self.keys = sorted({key for _, note in links for key in note})
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.palette = {k: palette[k] for k in self.keys}
        if not links or not self.keys or any(not c or not n for c, n in links):
            raise ValueError("Empty training link or output vocabulary")
        if any(
            len(raw) != CELLS or not any(raw) or sha256(raw).hexdigest() != key
            for key, raw in self.palette.items()
        ):
            raise ValueError("Invalid training ink")
        grouped = defaultdict(list)
        for clause, note in links:
            grouped[tuple(clause)].append(tuple(self.index[k] for k in note))
        self.lemmata = list(grouped)
        self.notes = list(grouped.values())
        self.tables = count_notes(note for block in self.notes for note in block)
        self.totals = {ctx: c.total() for ctx, c in self.tables.items()}
        unigrams = self.tables[()]
        self.base_total = self.totals[()] + len(self.keys) + 1
        self.base_best = min(unigrams, key=lambda k: (-unigrams[k], k))
        self.postings = defaultdict(list)
        for i, lemma in enumerate(self.lemmata):
            for n, counts in enumerate(features(lemma)):
                norm = math.sqrt(sum(v * v for v in counts.values()))
                for key, v in counts.items():
                    self.postings[n, key].append((i, v / norm))
        hist = np.zeros(256, dtype=np.float64)
        for key, raw in self.palette.items():
            values = np.frombuffer(raw, dtype=np.uint8)
            hist += np.bincount(values, minlength=256) * unigrams[self.index[key]]
        self.log_intensity = np.log2(0.95 * hist / hist.sum() + 0.05 / 256)
        excluded_log2 = [CELLS * self.log_intensity[0]]
        excluded_log2.extend(self.tile_log2(b) for b in self.palette.values())
        excluded = math.fsum(2.0**v for v in excluded_log2)
        if not 0 <= excluded < 1:
            raise ValueError("Degenerate escape channel")
        self.escape_log_z = math.log1p(-excluded) / math.log(2)
        # The largest individual unseen tile cannot displace the best discrete event.
        if math.log2(ESCAPE) + CELLS * max(
            self.log_intensity
        ) - self.escape_log_z >= math.log2((1 - ESCAPE) / (len(self.keys) + 1)):
            raise ValueError("Cannot certify exact greedy selection")

    def tile_log2(self, blob):
        if len(blob) != CELLS or not any(blob):
            raise ValueError("Escape requires one visible tile")
        return float(self.log_intensity[np.frombuffer(blob, dtype=np.uint8)].sum())

    def unseen_bits(self, blob):
        return -math.log2(ESCAPE) - self.tile_log2(blob) + self.escape_log_z

    def neighbours(self, lemma):
        sums = Counter()
        for n, counts in enumerate(features(lemma)):
            norm = math.sqrt(sum(v * v for v in counts.values()))
            for key, v in counts.items():
                for i, w in self.postings.get((n, key), ()):
                    sums[i] += 0.5 * (v / norm) * w
        return tuple(heapq.nsmallest(8, sums, key=lambda i: (-sums[i], i)))

    def policy(self, lemma=None):
        neighbours = self.neighbours(lemma) if lemma is not None else ()
        local = count_notes(note for i in neighbours for note in self.notes[i])
        return Policy(self, local, neighbours)


class Policy:
    def __init__(self, writer, local, neighbours):
        self.writer = writer
        self.local = local
        self.local_totals = {k: c.total() for k, c in local.items()}
        self.neighbours = neighbours

    def components(self, a, b):
        w = self.writer
        # A positive mixture of count maps. The first includes one pseudocount per event.
        parts = [(w.tables[()], 1 / w.base_total)]
        for ctx in ((b,), (a, b)):
            if ctx in w.tables:
                den = w.totals[ctx] + 8
                parts = [(c, weight * 8 / den) for c, weight in parts]
                parts.append((w.tables[ctx], 1 / den))
        if self.local:
            ctx = next(k for k in ((a, b), (b,), ()) if k in self.local)
            den = self.local_totals[ctx] + 16
            parts = [(c, weight * 16 / den) for c, weight in parts]
            parts.append((self.local[ctx], 1 / den))
        return parts

    @staticmethod
    def discrete(parts, k):
        return parts[0][1] + sum(c.get(k, 0) * v for c, v in parts)

    def best(self, a, b):
        parts = self.components(a, b)
        # Every event outside the sparse updates retains its scaled unigram rank.
        choices = {self.writer.base_best}
        for counts, _ in parts[1:]:
            choices.update(counts)
        return min(choices, key=lambda k: (-self.discrete(parts, k), k))

    def generate(self):
        a = b = START
        out = []
        cache = {}
        while len(out) < CAP:
            if (a, b) not in cache:
                cache[a, b] = self.best(a, b)
            c = cache[a, b]
            if c == EOS:
                return out, "eos"
            out.append(self.writer.keys[c])
            a, b = b, c
        return out, "cap"

    def score(self, note, palette):
        a = b = START
        counts = Counter()
        bits = Counter()
        for key in (*note, None):
            c = EOS if key is None else self.writer.index.get(key, UNKNOWN)
            group = "eos" if c == EOS else "unseen" if c == UNKNOWN else "seen"
            value = (
                self.writer.unseen_bits(palette[key])
                if c == UNKNOWN
                else -math.log2((1 - ESCAPE) * self.discrete(self.components(a, b), c))
            )
            counts[group] += 1
            bits[group] += value
            a, b = b, c
        return dict(counts=counts, bits=bits)
