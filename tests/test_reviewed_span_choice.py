from collections import Counter

import numpy as np
import pytest

from ilm.visual_lm.reviewed_span_choice import (
    Choice,
    FEATURES,
    Fluency,
    candidates,
    features,
)
from ilm.visual_lm.visual_span_grammar import Rule, SpanGrammar, Variable


def test_full_vocabulary_choice_preserves_parent_and_unseen_ink():
    v = Variable(0)
    g = SpanGrammar(
        [
            Rule((11, v, 12), ((11, v), (v, 12)), 3, frozenset({(1,)}), 0),
            Rule((11, v, 12), ((11, v), (12, v)), 2, frozenset({(1,)}), 1),
            Rule((11, v, 12), ((11, v), (12, v)), 2, frozenset({(2,)}), 2),
        ]
    )
    src = (11, 8583, 9201, 12)
    result = list(candidates(g, src))
    parent, idx = g.write(src, "flexible")
    assert (idx, tuple(map(tuple, parent))) == result[0]
    assert len(result) == 2
    assert result[1][1][1] == (12, 8583, 9201)
    assert list(candidates(g, src, 1)) == result[:1]
    assert list(candidates(g, (1, 2))) == [(None, ((1, 2),))]


def test_both_review_axes_fit_fractional_judgments_and_survive_unknowns():
    sources = [(4, 5, 6, 7), (4, 5, 6, 8), (7, 5, 4)]
    lm = Fluency.fit(sources)
    good = [(4, 5), (6, 7)]
    bad = [(4, 4, 4), (5, 5, 5)]
    rows = [(s, good, [1.0, 0.5]) for s in sources] + [
        (s, bad, [0.0, 0.5]) for s in sources
    ]
    model = Choice.fit(lm, rows)
    f = features((4, 5, 6, 7), good, lm)

    def logits(s):
        return model.axes[:, 0] + model.axes[:, 1:] @ ((s - model.center) / model.scale)

    assert logits(f)[0] > logits(features(sources[0], bad, lm))[0]
    assert abs(logits(f)[1]) < 1e-7
    assert np.isfinite(features((512,), ((513,),), lm)).all()
    assert len(f) == len(FEATURES)


def test_empty_or_invalid_choices_refused():
    g = SpanGrammar([])
    with pytest.raises(ValueError):
        list(candidates(g, ()))
    with pytest.raises(ValueError):
        list(candidates(g, (5,), 0))
    with pytest.raises(ValueError):
        features((3,), [(), (3,)], Fluency(Counter({3: 1}), {}))
