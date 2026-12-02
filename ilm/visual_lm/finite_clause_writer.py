"""Write an answer from a native pictured English sentence using a finite-clause reader."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ilm.visual_lm.finite_subject import FiniteSubject
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.reviewed_span_choice import ReviewedWriter
from ilm.visual_lm.span_image_writer import MODEL


class FiniteClauseWriter:
    def __init__(self, reader, chooser, parent=MODEL):
        self.production = ReviewedWriter(chooser, parent)
        self.reader = FiniteSubject.load(Path(reader))

    def answer(self, page, *, ordered=True):
        src, ink = self.production.encode_page(page)
        options, _, axis_probabilities = self.production.model.choose(
            self.production.parent.grammar, src
        )

        @lru_cache(maxsize=32)
        def log_complete(words):
            p = self.reader.posterior(tuple(ink[w] for w in words), ordered=ordered)
            if not np.isfinite(p) or not -1e-12 <= p <= 1 + 1e-12:
                raise ArithmeticError("Invalid finite-clause probability")
            return np.log(max(0.001, min(1.0, p)))

        score = np.log(axis_probabilities).sum(axis=1)
        for i, (_, groups) in enumerate(options):
            score[i] += sum(log_complete(group) for group in groups)
        rule, groups = options[int(np.argmax(score))]
        return render_answer([[ink[w] for w in group] for group in groups]), rule
