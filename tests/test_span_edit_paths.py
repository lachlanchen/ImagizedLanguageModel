"""Compare the numerical span index to explicitly painting every tiny address pair."""

from collections import defaultdict
from itertools import product

import pytest

from ilm.visual_lm.span_edit_paths import SpanEditIndex
from ilm.visual_lm.standalone_sentence import Page


def brute_force(page):
    n = len(page.sentence)
    removals = [(i, j) for i in range(n + 1) for j in range(i, n + 1)]
    insertions = [(None, 0, 0)]
    for field in ("title", "section", "before", "sentence", "after"):
        words = getattr(page, field)
        insertions.extend(
            (field, start, end)
            for start in range(len(words))
            for end in range(start + 1, len(words) + 1)
        )
    painted = defaultdict(list)
    for r, (i, j) in enumerate(removals):
        for d, (field, start, end) in enumerate(insertions):
            middle = getattr(page, field)[start:end] if field is not None else ()
            painted[page.sentence[:i] + middle + page.sentence[j:]].append((r, d))
    return removals, insertions, painted


@pytest.mark.parametrize(
    "sequence",
    [
        (),
        (0,),
        (1,),
        (0, 0),
        (1, 0, 1),
        (0, 0, 0, 0),
    ],
)
def test_exact_aliases_independent_of_field_uniqueness(sequence):
    page = Page((0, 1), (), (1, 1), sequence, (1, 0))
    ix = SpanEditIndex(page)
    cuts, donors, surfaces = brute_force(page)
    assert list(ix.removals) == ix.removals[:] == cuts
    assert list(ix.insertions) == ix.insertions[:] == donors
    # Compare both scoring direction and replay, including additions at either
    # end, deletions, all ways to copy the original and unknown target words.
    for target, expected in surfaces.items():
        actual = list(ix.paths(target))
        assert actual == expected
        assert all(ix.paint(*pair) == target for pair in actual)
    for length in range(4):
        for target in product((0, 1, 2), repeat=length):
            assert list(ix.paths(target)) == surfaces.get(target, [])


def test_identity_retains_each_empty_gap_and_all_identical_copied_words():
    x = b"same pictured word"
    page = Page((x,), (x,), (x,), (x, x), (x,))
    ix = SpanEditIndex(page)
    pairs = list(ix.paths(page.sentence))
    # Three empty gaps, six separate occurrences for each single-word cut,
    # and one full sentence span for the two-word cut.
    assert len(pairs) == 3 + 6 * 2 + 1
    assert [ix.removals[r] for r, d in pairs if d == 0] == [(0, 0), (1, 1), (2, 2)]
    assert list(ix.paths(())) == [(2, 0)]


def test_donor_never_crosses_field_boundary_and_keys_need_only_equality():
    # Opaque unhashable words; the object shared across regions is still two addresses.
    a, b = [13], [21]
    page = Page((a,), (b,), (), (), (a,))
    ix = SpanEditIndex(page)
    assert list(ix.paths((a, b))) == []
    assert list(ix.paths((a,))) == [(0, 1), (0, 3)]
    assert ix.paint(0, 2) == (b,)
    empty = SpanEditIndex(Page((), (), (), (), ()))
    assert list(empty.paths(())) == [(0, 0)]
    assert list(empty.paths((a,))) == []


def test_long_fields_have_real_unbounded_addresses_without_quadratic_allocation():
    title = tuple(range(10000))
    page = Page(title, (), (), (10001,), ())
    ix = SpanEditIndex(page)
    assert len(ix.insertions) == 1 + 10000 * 10001 // 2 + 1
    assert ix.insertions[-1] == ("sentence", 0, 1)
    target = title[150:9017]
    (pair,) = ix.paths(target)
    assert ix.removals[pair[0]] == (0, 1)
    assert ix.insertions[pair[1]] == ("title", 150, 9017)
    assert ix.paint(*pair) == target
    with pytest.raises(IndexError):
        _ = ix.insertions[len(ix.insertions)]
    # Likewise the cut catalogue for a long sentence remains directly indexable.
    long_source = SpanEditIndex(Page((), (), (), title, ()))
    assert len(long_source.removals) == 10001 * 10002 // 2
    assert long_source.removals[-1] == (10000, 10000)
    assert list(long_source.paths(())) == [(10000, 0)]
