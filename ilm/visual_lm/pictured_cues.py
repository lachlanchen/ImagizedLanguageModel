"""Locate a familiar cue by matching fragments of a new question image."""

import numpy as np
from ilm.visual_lm.glyph_request_memory import RequestMemory, cell_ids, fragments


class PicturedCues:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            glyphs, ids = data["glyphs"], data["indices"]
            offsets, groups = data["offsets"], data["groups"]
            if (
                glyphs.ndim != 3
                or glyphs.shape[1:] != (32, 32)
                or glyphs.dtype != np.uint8
                or len(offsets) != len(groups) + 1
                or offsets[0] != 0
                or offsets[-1] != len(ids)
                or np.any(np.diff(offsets) <= 0)
                or np.any(ids < 0)
                or np.any(ids >= len(glyphs))
            ):
                raise ValueError("Inconsistent question-image bank")
            if not np.array_equal(
                np.unique(groups), np.arange(len(np.unique(groups)))
            ) or not len(groups):
                raise ValueError("Missing question group")
            bank = [[] for _ in np.unique(groups)]
            for g, start, end in zip(groups, offsets[:-1], offsets[1:], strict=True):
                bank[g].append(glyphs[ids[start:end]])
        self._glyphs, self._ids, self._offsets, self._groups = (
            glyphs,
            ids,
            offsets,
            groups,
        )
        self.cues = [group[0] for group in bank]
        self.memory = RequestMemory(bank)

    def exemplars(self, group):
        return [
            self._glyphs[self._ids[self._offsets[i] : self._offsets[i + 1]]]
            for i in np.flatnonzero(self._groups == group)
        ]

    def select(self, indices):
        if len(indices) != len(self.cues):
            raise ValueError("The number of calibrated cues differs from the bank")
        chosen = []
        for group, index in enumerate(indices):
            ids = np.flatnonzero(self._groups == group)
            if not isinstance(index, int) or not 0 <= index < len(ids):
                raise ValueError("Calibrated cue outside its group")
            i = ids[index]
            chosen.append(
                self._glyphs[self._ids[self._offsets[i] : self._offsets[i + 1]]]
            )
        return chosen

    def locate(self, cells):
        if not len(cells):
            raise ValueError("Empty question image")
        m = self.memory
        ids = cell_ids(np.ascontiguousarray(cells, dtype=np.uint8))
        queries = [
            m.normalize(fragments(ids, n), idf)
            for n, idf in zip(m.orders, m.idf, strict=True)
        ]
        score = []
        for g, group in enumerate(m.bank):
            # Max over exemplars after combining orders; the classes have different sizes.
            score.append(
                max(
                    sum(
                        sum(v * q.get(f, 0.0) for f, v in index[g][i].items())
                        for index, q in zip(m.known, queries, strict=True)
                    )
                    / len(queries)
                    for i in range(len(group))
                )
            )
        return int(np.argmax(score)), score
