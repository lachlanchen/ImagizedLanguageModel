"""Counted word-image distributions on partially filled English definition canvases."""

from collections import Counter, defaultdict
from functools import partial
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from ilm import definition_count as native
from ilm import derivative_ink as ink

MAX_WORDS = 47
MODES = ("infill", "left")
HEAD, BASE = -2, -1
BOS, END, UNKNOWN = "begin", "end", "unseen"


def copy_actions(page):
    actions = {}
    for j, word in enumerate(page.gloss):
        actions.setdefault(word, -3-j)
    actions[page.head] = HEAD
    actions[page.base] = BASE
    return actions


def keys(affix, length, j, left, right):
    for scope in ("", affix):
        yield ("root", scope)
        yield ("position", scope, length, j)
        yield ("left", scope, left)
        yield ("right", scope, right)
        yield ("both", scope, left, right)


class Trainer:
    def __init__(self):
        self.words = {}
        self.tables = defaultdict(Counter)
        self.lengths = defaultdict(Counter)
        self.excluded = Counter()
        self.positions = 0

    def observe(self, page, words):
        length = len(words)
        if not 1 <= length <= MAX_WORDS:
            self.excluded[length] += 1
            return
        affix = page.affix.hex()
        self.lengths[""][length] += 1
        self.lengths[affix][length] += 1
        self.positions += length
        copies = copy_actions(page)
        actions = [copies[w] if w in copies else self.words.setdefault(w, len(self.words)) for w in words]
        for j, action in enumerate(actions):
            left = actions[j-1] if j else BOS
            right = actions[j+1] if j+1 < length else END
            for key in keys(affix, length, j, left, right):
                self.tables[key][action] += 1

    def state(self):
        return dict(words=[w.hex() for w in self.words],
                    lengths=[[scope, list(counts.items())] for scope,counts in self.lengths.items()],
                    tables=[[key, list(counts.items())] for key,counts in self.tables.items()])


class Counts:
    def __init__(self, pairs):
        entries = np.asarray(pairs, dtype=np.int64)
        self.actions = entries[:, 0]
        self.counts = entries[:, 1]
        self.total = int(self.counts.sum())


class Model:
    def __init__(self, state):
        self.words = tuple(bytes.fromhex(s) for s in state["words"])
        self.literals = {w:i for i,w in enumerate(self.words)}
        self.tables = {tuple(key):Counts(pairs) for key,pairs in state["tables"]}
        self.length_tables = {}
        for scope, pairs in state["lengths"]:
            row = np.zeros(MAX_WORDS, dtype=np.float64)
            for length, n in pairs:
                row[length-1] = n
            self.length_tables[scope] = row
        self.root = self.tables["root", ""]
        # A negative action indexes a copy route at the end of the action vector.
        self.copy_slots = max(2, -int(self.root.actions.min()))
        self.width = len(self.words) + self.copy_slots

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        fit = json.loads((path/"fit.json").read_bytes())
        raw = (path/"counts.json.gz").read_bytes()
        if sha256(raw).hexdigest() != fit["files"]["counts.json.gz"]:
            raise ValueError("Count state differs from the fit receipt")
        return cls(json.loads(gzip.decompress(raw)))

    def session(self, png):
        return Session(self, native.Page.read(png))

    def predict(self, png, mode="infill"):
        session = self.session(png)
        lengths = session.lengths()
        length = int(np.argmax(lengths)) + 1
        canvas = [None] * length
        trace = []
        for _ in range(length):
            j, p = session.select(canvas, mode)
            k = int(np.argmax(p))
            canvas[j] = session.surfaces[k]
            trace.append(dict(position=j, key=canvas[j].hex(), probability=float(p[k])))
        text = " ".join(native.spelling(w) for w in canvas)
        return dict(png=ink.answer(text), text=text, length=length, planned_length=length,
                    length_probability=float(lengths[length-1]), stop="length_complete", trace=trace)

    def score(self, png, words, mode="infill"):
        session = self.session(png)
        length = len(words)
        if not 1 <= length <= MAX_WORDS:
            return math.inf
        prob = session.lengths()[length-1]
        if not prob:
            return math.inf
        bits = -math.log2(prob)
        canvas = [None]*length
        for _ in range(length):
            j, probabilities = session.select(canvas, mode)
            k = session.index.get(words[j])
            if k is None or probabilities[k] == 0:
                return math.inf
            bits -= math.log2(probabilities[k])
            canvas[j] = words[j]
        return bits


class Session:
    def __init__(self, model, page):
        self.model = model
        self.affix = page.affix.hex()
        self.copies = copy_actions(page)
        self.surfaces = tuple(sorted(set(model.words).union(self.copies)))
        self.index = {w:i for i,w in enumerate(self.surfaces)}
        self.action_to_word = np.full(model.width, -1, dtype=np.int64)
        self.action_to_word[:len(model.words)] = [self.index[w] for w in model.words]
        self.action_to_word[BASE] = self.index[page.base]
        self.action_to_word[HEAD] = self.index[page.head]
        for j, w in enumerate(page.gloss[:model.copy_slots-2]):
            self.action_to_word[-3-j] = self.index[w]
        self.legal = self.action_to_word >= 0
        self.modal_cache = {}

    def lengths(self):
        prior = self.model.length_tables[""]
        prior = prior / prior.sum()
        local = self.model.length_tables.get(self.affix)
        if local is None:
            return prior
        return (local + 8*prior) / (local.sum()+8)

    def action(self, word):
        if word is None:
            return None
        if word in self.copies:
            return self.copies[word]
        return self.model.literals.get(word, UNKNOWN)

    def interpolate(self, parts, key):
        counts = self.model.tables.get(key)
        if counts is None:
            return parts
        denominator = counts.total + 8
        return [(table, weight*(8/denominator)) for table,weight in parts] + [(counts,1/denominator)]

    def scoped(self, parts, tag, *args):
        global_parts = self.interpolate(parts, (tag, "", *args))
        return self.interpolate(global_parts, (tag, self.affix, *args))

    def neighbours(self, canvas, j):
        left = self.action(canvas[j-1]) if j else BOS
        right = self.action(canvas[j+1]) if j+1 < len(canvas) else END
        return left, right

    def posterior(self, canvas, j):
        if not 1 <= len(canvas) <= MAX_WORDS or not 0 <= j < len(canvas) or canvas[j] is not None:
            raise ValueError("Expected a blank slot on a supported canvas")
        root = self.model.root
        parts = self.interpolate([(root, 1/root.total)], ("root", self.affix))
        parts = self.scoped(parts, "position", len(canvas), j)
        left, right = self.neighbours(canvas,j)
        if left is not None and right is not None:
            both = self.scoped(parts,"left",left) + self.scoped(parts,"right",right)
            parts = self.scoped([(t, w*0.5) for t,w in both], "both", left, right)
        elif left is not None:
            parts = self.scoped(parts, "left", left)
        elif right is not None:
            parts = self.scoped(parts, "right", right)
        actions = np.zeros(self.model.width, dtype=np.float64)
        for table, weight in parts:
            actions[table.actions] += weight * table.counts
        surface = np.bincount(self.action_to_word[self.legal], weights=actions[self.legal],
                              minlength=len(self.surfaces))
        total = float(surface.sum())
        if total <= 0:
            raise ValueError("No legal word at this position")
        return surface / total

    def confidence(self, canvas, j):
        key = (len(canvas), j, *self.neighbours(canvas,j))
        if key not in self.modal_cache:
            self.modal_cache[key] = float(self.posterior(canvas,j).max())
        return self.modal_cache[key]

    def select(self, canvas, mode):
        blanks = [j for j, w in enumerate(canvas) if w is None]
        if not blanks or mode not in MODES:
            raise ValueError("Expected an unfinished canvas and a known reveal mode")
        j = blanks[0] if mode == "left" else max(blanks, key=partial(self.confidence, canvas))
        return j, self.posterior(canvas,j)
