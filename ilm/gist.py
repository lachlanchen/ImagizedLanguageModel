"""Reading for meaning in one pass (development for E60).

A fast reader does not decode a page letter by letter. Here a passage is given as
line images; every run of ink is looked at once, on its own, and matched to a form
the learner already has (`Glance`). No search, no order, no character code. The
signs between word gaps are a word; the passage becomes one superposed field, the
count of each of its word forms (and of each neighbouring pair). Every layer of
meaning is then a readout of that one field against images counted from labelled
passages (`Layer`): what it is about, what it feels like, whether its words stand in
an order the reader has met. The mathematics is in `IlmTheory/Layers.lean`.
"""

import collections

import numpy as np
import torch

from ilm import lines

ALIKE, SPLIT, SEEN, WIDTH = 0.97, 0.95, 3, 64


def wrap(text, width=WIDTH):
    """Lines of at most `width` characters, broken at spaces."""
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w) if cur else w
    if cur:
        out.append(cur)
    return out


class Glance:
    """The learner's forms, found from line images alone, and the one-pass reading of a line."""

    def __init__(self, eye):
        self.eye, self.reps, self.strips, self.size = eye, [], [], []
        self.parts, self.gap, self._gaps = {}, None, []

    def _pieces(self, images):
        cells, raw, gaps, line = [], [], [], []
        for k, im in enumerate(images):
            R = lines.atoms(im, wide=10 ** 9)
            cells += [lines.centred(im[:, a:b]) for a, b in R]
            raw += [im[:, a:b] for a, b in R]
            gaps += [-1] + [R[j][0] - R[j - 1][1] for j in range(1, len(R))]
            line += [k] * len(R)
        return cells, raw, np.asarray(gaps, np.int64), np.asarray(line, np.int64)

    def look(self, images, grow=False, nearest=False, chunk=8192):
        """One look at every run of ink of these lines. Returns (form of each piece or -1, gap before it, its line).
        grow: a piece like no form starts one (learning). nearest: take the most alike form however unlike (an unfamiliar face)."""
        cells, raw, gaps, line = self._pieces(images)
        form = np.full(len(cells), -1, np.int64)
        for s in range(0, len(cells), chunk):
            seen = self.eye.look(np.stack(cells[s : s + chunk]))
            ok = np.zeros(len(seen), bool)
            if self.reps:
                best = self.eye.match(seen, torch.stack(self.reps)).max(1)
                ok = np.ones(len(seen), bool) if nearest else (best.values >= ALIKE).numpy()
                form[s : s + chunk][ok] = best.indices.numpy()[ok]
            if grow:
                base = len(self.reps)
                for a in np.flatnonzero(~ok):
                    j = -1
                    if len(self.reps) > base:
                        m = self.eye.match(seen[a : a + 1], torch.stack(self.reps[base:]))[0]
                        k = int(m.argmax())
                        j = base + k if float(m[k]) >= ALIKE else -1
                    if j < 0:
                        self.reps.append(seen[a])
                        self.strips.append(raw[s + a].copy())
                        self.size.append(0)
                        j = len(self.reps) - 1
                    form[s + a] = j
        if grow:
            for f in form[form >= 0]:
                self.size[f] += 1
            if len(self._gaps) < 200000:
                self._gaps += gaps[gaps >= 0].tolist()
        return form, gaps, line

    def settle(self):
        """After learning: the word gap of the learner's print, and which forms are two known forms side by side."""
        self.gap = lines.space_gap_mixture(np.asarray(self._gaps), cap=97)
        K, size = len(self.reps), np.asarray(self.size)
        width = np.array([s.shape[1] for s in self.strips])
        Rt, solid, self.parts = torch.stack(self.reps), np.zeros(K, bool), {}
        for f in np.argsort(width, kind="stable"):
            strip, w = self.strips[f], int(width[f])
            cand = np.flatnonzero(solid & (width < w) & (size >= SEEN))
            if w < 8 or len(cand) < 2:
                solid[f] = True
                continue
            xs = list(range(3, w - 2))
            halves = np.stack([lines.centred(strip[:, :x]) for x in xs] + [lines.centred(strip[:, x:]) for x in xs])
            M = self.eye.match(self.eye.look(halves), Rt[torch.as_tensor(cand)]).numpy()
            left, right = M[: len(xs)], M[len(xs) :]
            both = np.minimum(left.max(1), right.max(1))
            k = int(both.argmax())
            if both[k] >= SPLIT:
                self.parts[int(f)] = (int(cand[left[k].argmax()]), int(cand[right[k].argmax()]))
            else:
                solid[f] = True

    def spell(self, f):
        return self.spell(self.parts[f][0]) + self.spell(self.parts[f][1]) if f in self.parts else (f,)

    def words(self, form, gaps, line, gap=None):
        """The words of each line: tuples of signs between word gaps (a piece like no form makes its word unknown: None)."""
        gap = self.gap if gap is None else gap
        out, cur, bad, last = collections.defaultdict(list), [], False, None
        for f, g, k in zip(form, gaps, line):
            if (g < 0 or g > gap or k != last) and (cur or bad):
                out[last].append(None if bad else tuple(cur))
                cur, bad = [], False
            last = k
            if f < 0:
                bad = True
            else:
                cur.extend(self.spell(int(f)))
        if cur or bad:
            out[last].append(None if bad else tuple(cur))
        return out


class Layer:
    """One layer of meaning: an image for each class over the words, counted from labelled passages.
    The fit of a passage to a class is the sum over its words of the class's image there (a readout of
    the passage's superposed field); the class with the best fit plus its log share is read off."""

    def __init__(self, passages, labels, kappa=1.0):
        C = int(max(labels)) + 1
        self.index, counts = {}, []
        for words, y in zip(passages, labels):
            for w in words:
                if w is None:
                    continue
                i = self.index.setdefault(w, len(self.index))
                if i == len(counts):
                    counts.append(np.zeros(C))
                counts[i][y] += 1
        N = np.stack(counts)
        self.prior = np.log(np.bincount(labels, minlength=C) / len(labels))
        self.image = np.log((N + kappa) / (N.sum(0) + kappa * len(N)))

    def fit(self, words):
        idx = [self.index[w] for w in words if w is not None and w in self.index]
        return self.prior + self.image[idx].sum(0), len(idx)

    def read(self, words):
        return int(np.argmax(self.fit(words)[0]))


class Order:
    """The layer of neighbouring pairs: the share of a passage's pairs of neighbouring words that the
    reader has met side by side before. Words in their written order score high; shuffled, low."""

    def __init__(self, passages):
        self.pairs = set()
        for words in passages:
            self.pairs.update((a, b) for a, b in zip(words, words[1:]) if a is not None and b is not None)

    def share(self, words):
        P = [(a, b) for a, b in zip(words, words[1:]) if a is not None and b is not None]
        return sum(p in self.pairs for p in P) / len(P) if P else 0.0
