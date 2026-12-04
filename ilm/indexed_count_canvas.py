"""Restore the fitted order once and insert source-only words at their exact ranks."""

from bisect import bisect_left
from collections.abc import Mapping
from time import perf_counter

import numpy as np

from ilm import masked_count_definition as canvas
from ilm.definition_count import Page


class SurfaceIndex(Mapping):
    def __init__(self, model, copies):
        known = model.sorted_words
        self._known_ranks = model.sorted_ranks
        extras = sorted(w for w in copies if w not in self._known_ranks)
        ranks = [bisect_left(known,w) for w in extras]
        self._extras = {w:rank+i for i,(w,rank) in enumerate(zip(extras,ranks))}
        shifts = np.zeros(len(known)+1,dtype=np.int64)
        if ranks:
            np.add.at(shifts,ranks,1)
        self.shifts = np.cumsum(shifts)
        words, cursor = [], 0
        for w,rank in zip(extras,ranks):
            words.extend(known[cursor:rank])
            words.append(w)
            cursor = rank
        words.extend(known[cursor:])
        self.words = tuple(words)

    def __getitem__(self, word):
        rank = self._known_ranks.get(word)
        if rank is None:
            return self._extras[word]
        return rank + int(self.shifts[rank])

    def __iter__(self):
        return iter(self.words)

    def __len__(self):
        return len(self.words)


class IndexedSession(canvas.Session):
    def __init__(self, model, page):
        self.model = model
        self.affix = page.affix.hex()
        self.copies = canvas.copy_actions(page)
        self.index = SurfaceIndex(model,self.copies)
        self.surfaces = self.index.words
        self.action_to_word = np.full(model.width,-1,dtype=np.int64)
        ranks = model.literal_ranks
        self.action_to_word[:len(ranks)] = ranks + self.index.shifts[ranks]
        self.action_to_word[canvas.BASE] = self.index[page.base]
        self.action_to_word[canvas.HEAD] = self.index[page.head]
        for j,word in enumerate(page.gloss[:model.copy_slots-2]):
            self.action_to_word[-3-j] = self.index[word]
        self.legal = self.action_to_word >= 0
        self.modal_cache = {}


class IndexedModel(canvas.Model):
    def __init__(self, state):
        super().__init__(state)
        start = perf_counter()
        self.sorted_words = tuple(sorted(self.words))
        self.sorted_ranks = {word:rank for rank,word in enumerate(self.sorted_words)}
        self.literal_ranks = np.array([self.sorted_ranks[w] for w in self.words],dtype=np.int64)
        self.index_seconds = perf_counter() - start

    def session(self, png):
        return IndexedSession(self,Page.read(png))
