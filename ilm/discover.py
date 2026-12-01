"""Structure found from the text itself (development for E61).

The learner is given rows of signs and nothing else: no word boundaries, no
dictionary, no grammar. By counting it finds
  * the words: a boundary stands between two neighbouring signs where what follows is
    hard to tell from what came before, and what came before from what follows
    (`Words`);
  * the classes of words: words that stand in the same places are of one class
    (`classes`);
  * which different spellings are one word: words that keep the same company and
    share signs (`company`, `alike`).
"""

import collections
import math

import numpy as np


def signs_of(word):
    """A written word as a tuple of signs; `<g>...</g>` names one sign that has no code point."""
    out, i = [], 0
    while i < len(word):
        if word.startswith("<g>", i):
            j = word.index("</g>", i)
            out.append(word[i : j + 4])
            i = j + 4
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class Words:
    """Word boundaries from counts of neighbouring signs. For the place between signs a and b the learner
    asks how surprising b is after a and a before b: s = -log2 p(b | a) - log2 p(a | b). Inside a word the
    signs foretell each other; across a boundary they do not. A boundary is put where s exceeds `cut`."""

    def __init__(self, rows):
        self.pair, self.left, self.right = collections.Counter(), collections.Counter(), collections.Counter()
        for r in rows:
            for a, b in zip(r, r[1:]):
                self.pair[(a, b)] += 1
                self.left[a] += 1
                self.right[b] += 1
        self.cut = None

    def surprise(self, a, b):
        n = self.pair.get((a, b), 0) + 0.5
        return -math.log2(n / (self.left.get(a, 0) + 1.0)) - math.log2(n / (self.right.get(b, 0) + 1.0))

    def settle(self, rows, per_word=None):
        """The cut that gives the learner's words a chosen mean length, or, with none chosen, the cut between
        the two kinds of place (Otsu on the surprises of the text's own places): no label is used."""
        s = np.array([self.surprise(a, b) for r in rows for a, b in zip(r, r[1:])])
        if per_word is not None:
            self.cut = float(np.quantile(s, 1 - 1 / per_word))
            return self.cut
        g = np.sort(s)
        csum = np.cumsum(g)
        k = np.arange(1, len(g))
        m1, m2 = csum[k - 1] / k, (csum[-1] - csum[k - 1]) / (len(g) - k)
        j = int(np.argmax(k * (len(g) - k) * (m1 - m2) ** 2))
        self.cut = float((g[j] + g[j + 1]) / 2)
        return self.cut

    def boundaries(self, row):
        return [self.surprise(a, b) > self.cut for a, b in zip(row, row[1:])]

    def cut_row(self, row):
        out, cur = [], [row[0]] if row else []
        for sign, b in zip(row[1:], self.boundaries(row)):
            if b:
                out.append(tuple(cur))
                cur = []
            cur.append(sign)
        if cur:
            out.append(tuple(cur))
        return out


def company(sentences, anchors=200, reach=1, min_count=5):
    """For every word met at least `min_count` times: the image of the company it keeps, the log-ratio of
    how often each of the `anchors` most frequent words stands at each place within `reach` before and
    after it, against chance. Returns (words, images)."""
    cnt = collections.Counter(w for s in sentences for w in s)
    top = [w for w, _ in cnt.most_common(anchors)]
    aidx = {w: i for i, w in enumerate(top)}
    words = [w for w, c in cnt.items() if c >= min_count]
    widx = {w: i for i, w in enumerate(words)}
    D = 2 * reach * (anchors + 1)
    N = np.zeros((len(words), D))
    for s in sentences:
        for t, w in enumerate(s):
            if w not in widx:
                continue
            for d in range(1, reach + 1):
                for side, u in ((0, t - d), (1, t + d)):
                    col = (side * reach + d - 1) * (anchors + 1)
                    N[widx[w], col + (aidx.get(s[u], anchors) if 0 <= u < len(s) else anchors)] += 1  # the last column: no anchor there (rare word or the row's edge)
    p = N.sum(0) / max(N.sum(), 1)
    T = np.log((N + 0.5) / ((N.sum(1, keepdims=True) / (2 * reach) + 0.5 * (anchors + 1)) * np.maximum(p * 2 * reach, 1e-12)))
    return words, T


def classes(images, k, rounds=50, seed=0):
    """Words that keep the same company, grouped: k-means on the images made unit length. Returns the class of each word."""
    X = images / np.maximum(np.linalg.norm(images, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    lab = np.zeros(len(X), np.int64)
    for _ in range(rounds):
        new = np.argmax(X @ C.T, 1)
        if (new == lab).all():
            break
        lab = new
        for c in range(k):
            if (lab == c).any():
                C[c] = X[lab == c].mean(0)
                C[c] /= max(np.linalg.norm(C[c]), 1e-12)
    return lab


def alike(a, b):
    """How much two spellings share: signs in common over signs in all (as sets)."""
    A, B = set(a), set(b)
    return len(A & B) / max(len(A | B), 1)
