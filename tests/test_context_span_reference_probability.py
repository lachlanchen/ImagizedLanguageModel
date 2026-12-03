from collections import defaultdict
from math import exp, fsum, log
from types import SimpleNamespace

import pytest
import torch

from ilm.visual_lm.span_edit_paths import SpanEditIndex
from ilm.visual_lm.standalone_sentence import Page
from scripts.audit_context_span_reference_probability import (
    SurfaceScores,
    compare_entries,
)


@pytest.mark.parametrize("sentence", [(1,), (1, 1), (1, 2, 1)])
def test_double_precision_recount_includes_each_distinct_address(sentence):
    page = Page((1, 2), (), (2, 1), sentence, (1,))
    grid = SpanEditIndex(page)
    p = SimpleNamespace(page=page, paths=grid)
    rng = torch.Generator().manual_seed(207)

    def logs(shape):
        return torch.randn(shape, generator=rng).log_softmax(-1)

    tables = logs(3), logs((2, len(grid.removals))), logs((2, len(grid.insertions)))
    scores = SurfaceScores(p, tables)
    g, d, c = tables
    mass = defaultdict(list)
    mass[sentence].append(exp(float(g[0])))
    routes = defaultdict(int)
    cuts = [
        (i, j) for i in range(len(sentence) + 1) for j in range(i, len(sentence) + 1)
    ]
    donors = [()] + [
        w[i:j]
        for w in (page.title, page.section, page.before, page.sentence, page.after)
        for i in range(len(w))
        for j in range(i + 1, len(w) + 1)
    ]
    for ri, (i, j) in enumerate(cuts):
        for ci, words in enumerate(donors):
            target = sentence[:i] + words + sentence[j:]
            routes[target] += 1
            for k in range(2):
                mass[target].append(
                    exp(float(g[k + 1]) + float(d[k, ri]) + float(c[k, ci]))
                )
    for target, terms in mass.items():
        observed = scores.inspect(target)
        assert observed["address_pairs"] == routes[target]
        assert observed["direct_keep"] == (target == sentence)
        for key in ("logp64", "logp_product"):
            assert abs(observed[key] - log(fsum(terms))) < 1e-13
    assert abs(scores.total_mass - fsum(fsum(terms) for terms in mass.values())) < 1e-14
    assert scores.inspect((9,)) is None


def test_near_ties_keep_their_strict_sign():
    scores = compare_entries(
        [(1e-8, False), (-1e-6, False), (0.0, True), (0.0, False), (-2.0, False)]
    )
    assert scores == dict(
        higher=1,
        tied=2,
        lower=2,
        equal_surface_ties=1,
        distinct_surface_ties=1,
        higher_within_1e_6=1,
        lower_within_1e_6=1,
    )
