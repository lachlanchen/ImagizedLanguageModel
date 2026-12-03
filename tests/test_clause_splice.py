"""Exact production coverage and learning checks on constructed native images."""

from itertools import product

import pytest

from ilm.visual_lm import clause_splice as splice
from ilm.visual_lm.clause_splice import ClauseSpliceWriter, align


def tile(i):
    return bytes([i]) * 1024


DOT = tile(250)


def render(words, plan, period=DOT):
    cut, resume, start, end = plan
    return words[:cut] + (period,), words[start:end] + words[resume:]


def test_alignment_agrees_with_exhaustive_small_action_space():
    # Repetition makes many different plans write identical native tuples.
    for n in range(2, 6):
        for values in product((1, 2), repeat=n):
            words = tuple(map(tile, values))
            expected = {}
            for cut in range(1, n):
                for resume in range(cut, n):
                    for length in range(resume + 1):
                        starts = range(resume - length + 1) if length else (0,)
                        for start in starts:
                            plan = cut, resume, start, start + length
                            expected.setdefault(render(words, plan), plan)
            for cut in range(1, n):
                first = words[:cut] + (DOT,)
                for length in range(1, n + 1):
                    for second in product((tile(1), tile(2)), repeat=length):
                        pair = first, second
                        assert align(words, pair, DOT) == expected.get(pair)


def test_closure_gap_and_unreachable_revisions():
    a, b, c, link, d = map(tile, range(1, 6))
    words = a, DOT, b, c, link, d
    assert align(words, ((a, DOT, DOT), (b, c, link, d)), DOT) == (2, 2, 0, 0)
    assert align(words, ((a, DOT), (c, d)), DOT) == (1, 5, 3, 4)
    assert align(words, ((a, DOT), (link, d)), DOT) == (1, 4, 0, 0)
    for targets in [
        ((DOT,), (d,)), ((a, b), (d,)), ((b, DOT), (d,)), ((a, DOT), ()),
        ((a, DOT), (b,)), ((a, DOT), (d, d)), ((a, DOT), (a, c, d)),
    ]:
        assert align(words, targets, DOT) is None
    whole_second = ((a, DOT, b, DOT), words)
    assert align(words, whole_second, DOT) == (3, 3, 0, 3)


def test_pixel_identity_and_fold_exclusion():
    words = tuple(map(tile, (1, 2, 3, 3, 4)))
    first, second = render(words, (2, 4, 0, 1))
    same_pixels = bytes(bytearray(second[0]))
    assert align(words, (first, (same_pixels, *second[1:])), DOT) == (2, 4, 0, 1)
    changed = same_pixels[:-1] + b"\x02"
    assert align(words, (first, (changed, *second[1:])), DOT) is None

    rows = [(77, words, (first, second))]
    _, examples, lexicon, endings, last_cells = splice._read(rows, DOT)
    event = examples[0]
    counts = splice._counts(examples, len(lexicon.whole))[event.fold]
    assert counts[event.words[2], 0] == counts[event.words[2], 3] == 2
    tables, _ = splice._optics(examples, lexicon, endings, last_cells)
    assert not tables[event.fold].rates[0].any()
    assert tables[(event.fold + 1) % 4].rates[0][event.words[2], 2] > 0


def synthetic(i, left, link, with_opening):
    # Vary the cut, the number of skipped images, the opening address and length.
    opening = (tile(22), tile(23)) if left else (tile(23),)
    prefix = (tile(10),) * left + opening + (tile(31), tile(40))
    bridge = (tile(41), tile(42))[:link]
    suffix = (tile(51 if with_opening else 52), tile(i))
    words = prefix + bridge + suffix
    start = left if with_opening else 0
    end = left + len(opening) if with_opening else 0
    return words, (len(prefix), len(prefix) + link, start, end)


class OnePass:
    def __init__(self):
        self.consumed = False

    def __iter__(self):
        assert not self.consumed
        self.consumed = True
        for i, left, gap, opening in product(range(60, 80), (0, 1), (0, 1, 2), (False, True)):
            words, plan = synthetic(i, left, gap, opening)
            yield i, words, render(words, plan)
        yield "inexpressible", (tile(1), tile(2)), ((tile(3), DOT), (tile(4),))


@pytest.fixture(scope="module")
def writer():
    return ClauseSpliceWriter.fit(OnePass(), period=DOT)


def test_learned_cut_resume_variable_copy_and_control(writer):
    assert (writer.n_seen, writer.n_aligned, writer.n_copied) == (241, 240, 120)
    for left, gap, opening in product((0, 1), (0, 1, 2), (False, True)):
        words, expected = synthetic(101, left, gap, opening)
        assert writer.plan(words) == expected
        first, second = writer.write(words)
        assert (first, second) == render(words, expected)
        assert writer.write(words, copy=False) == (first, words[expected[1]:])
        assert second[-1] is words[-1]


def test_atomic_restore(writer, tmp_path):
    path = tmp_path / "nested" / "writer"
    writer.save(path)
    writer.save(path)
    restored = ClauseSpliceWriter.load(path)
    for opening in (False, True):
        words, _ = synthetic(111, 1, 2, opening)
        assert restored.plan(words) == writer.plan(words)
        for copy in (False, True):
            assert restored.write(words, copy=copy) == writer.write(words, copy=copy)
    assert list(path.parent.iterdir()) == [path]


def test_one_class_shortest_page_and_bad_inputs():
    a, b = tile(1), tile(2)
    for copy_span in ((0, 0), (0, 1)):
        plan = (1, 1, *copy_span)
        words = (a, b)
        model = ClauseSpliceWriter.fit([(1, words, render(words, plan))], period=DOT)
        assert model.plan(words) == plan
        with pytest.raises(ValueError):
            model.plan((a,))
    with pytest.raises(ValueError, match="reachable"):
        ClauseSpliceWriter.fit([(2, (a, b), ((a, DOT), (a,)))], period=DOT)
    with pytest.raises(ValueError):
        ClauseSpliceWriter.fit([], period=b"bad")
