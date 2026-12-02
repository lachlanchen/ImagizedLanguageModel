"""Synthetic native word IDs only. No dataset, motor bank or model checkpoint."""

from itertools import combinations, product
import json

import pytest

from ilm.visual_lm.visual_span_grammar import SpanGrammar, Variable, _align, _positions, _unique_binding


def flipped(left, right):
    return ((*left, 10, *right), [[*right, -9, *left], [*left, 91]])


def test_copy_reorder_repeat_and_novel_signed_handles(tmp_path):
    examples = [flipped([21], [41, 42]), flipped([22, 23], [43])]
    grammar = SpanGrammar.fit(examples, frequent=())
    assert len(grammar.rules) == 1
    assert grammar.rules[0].support == 2
    assert grammar.rules[0].widths == {(1, 2), (2, 1)}
    for source, target in examples:
        for arm in ("fixed", "flexible"):
            assert grammar.write(source, arm) == (target, 0)

    source, target = flipped([-40, 0], [46, 47])
    assert grammar.write(source, "flexible") == (target, 0)
    assert grammar.write(source, "fixed") == ([list(source)], None)
    assert grammar.write(source, "reader") == ([list(source)], None)
    # Both individual lengths were seen, but never this tuple.
    source2, target2 = flipped([1], [2, 3])
    assert grammar.write(source2, "fixed") == (target2, 0)
    assert grammar.literal_ids() == {10, -9, 91}
    path = tmp_path / "portable" / "grammar.json"
    grammar.save(path)
    saved = path.read_bytes()
    restored = SpanGrammar.load(path)
    assert restored.rules == grammar.rules
    assert restored.literal_ids() == grammar.literal_ids()
    assert restored.write(source, "flexible") == (target, 0)
    assert restored.write(source, "fixed") == ([list(source)], None)
    assert set(json.loads(saved)) == {"version", "rules"}
    restored.save(path)
    assert path.read_bytes() == saved


def test_longest_then_earliest_source_position_per_clause():
    source = (4, 8, 5, 4, 8, 6)
    assert _align(source, _positions(source), (4, 8, 6, 99, 4, 8)) == [(3, 6), 99, (0, 2)]
    assert _align(source, _positions(source), (4, 8)) == [(0, 2)]


def test_frequent_copied_boundaries_and_overlapping_alignments():
    def example(a, b, c):
        return ([a, 7, b, 10, c], [[a, 7, b], [b, 99, c]])

    rows = [example(11, 12, 13), example(21, 22, 23)]
    assert not SpanGrammar.fit(rows, frequent=[]).rules  # adjacent copied partitions
    grammar = SpanGrammar.fit(rows, frequent=[7])
    assert grammar.literal_ids() == {7, 10, 99}
    assert grammar.rules[0].source == (Variable(0), 7, Variable(1), 10, Variable(2))
    assert grammar.write([1, 2, 7, 3, 4, 10, 5], "flexible") == ([[1, 2, 7, 3, 4], [3, 4, 99, 5]], 0)

    def internal(a, b, c):
        return ([a, 7, b, 8, c], [[a, 7, b, 8], [c]])

    g = SpanGrammar.fit([internal(1, 2, 3), internal(4, 5, 6)], frequent=[7, 8])
    # The frequent 7 is internal to one copied partition and can change with it.
    assert g.literal_ids() == {8}
    assert g.write([0, 8, 3], "flexible") == ([[0, 8], [3]], 0)


def test_computed_anchors_and_no_training_exemplars_in_literals():
    def row(a, b):
        return ([0, a, 1, 2, b, 3], [[0, a, 1], [2, b, 3]])

    # The four boundary IDs are more frequent than any individual copied filler.
    g = SpanGrammar.fit(row(i, i + 2000) for i in range(101, 211))
    assert g.literal_ids() == {0, 1, 2, 3}
    assert g.rules[0].support == 110
    assert g.write([0, -2, -1, 1, 2, -3, 3], "flexible") == ([[0, -2, -1, 1], [2, -3, 3]], 0)


def test_support_is_distinct_sources_for_the_entire_rule_and_nonempty_spans():
    a, b = flipped([1], [2]), flipped([3], [4])
    g = SpanGrammar.fit([a, a, b, b, a], frequent=())
    assert g.rules[0].support == 2
    for source in ([10, 1], [1, 10], [1, 2], []):
        for arm in ("fixed", "flexible"):
            assert g.write(source, arm) == ([source], None)
    assert not SpanGrammar.fit([a, a], frequent=()).rules
    assert not SpanGrammar.fit([a, (b[0], [[4, -8, 3], [3, 91]])], frequent=()).rules
    assert not SpanGrammar.fit([([i, 10], [[200], [201]]) for i in (1, 2)], frequent=()).rules
    assert not SpanGrammar.fit([([i], [[i], [i]]) for i in (1, 2)], frequent=()).rules
    assert not SpanGrammar.fit([([i, 10, 9], [[i, 9], [i]]) for i in (1, 2)], frequent=()).rules


def test_unambiguous_before_width_filter_and_at_training():
    g = SpanGrammar.fit([flipped([1], [2, 3]), flipped([4], [5, 6])], frequent=())
    source = [7, 10, 10, 8]
    # Both 10s permit a binding. Only the first yields a fitted width tuple.
    for arm in ("fixed", "flexible"):
        assert g.write(source, arm) == ([source], None)
    # Each induced source pattern has a second parse, although the known
    # training alignment itself can reconstruct the target exactly.
    rows = [flipped([i], [10, j]) for i, j in [(1, 2), (3, 4)]]
    assert not SpanGrammar.fit(rows, frequent=()).rules


def test_two_arms_rank_full_support_then_literal_count_then_encounter():
    def generic(a, *tail):
        return ([a, 10, *tail], [[a, 77], list(tail)])

    def specific(a, b):
        return ([a, 10, 11, b], [[b, 88], [a]])

    rows = [generic(21, 31), specific(41, 51), generic(22, 32), specific(42, 52)]
    source = [1, 10, 11, 2]
    expected_generic, expected_specific = [[1, 77], [11, 2]], [[2, 88], [1]]
    tied = SpanGrammar.fit(rows, frequent=())
    assert tied.write(source, "flexible") == (expected_specific, 0)
    stronger = SpanGrammar.fit(rows + [generic(23, 33)], frequent=())
    assert stronger.write(source, "flexible") == (expected_generic, 0)
    assert stronger.write(source, "fixed") == (expected_specific, 1)
    shared_priority = SpanGrammar.fit(rows + [generic(23, 33, 34)], frequent=())
    # Generic has only one witness of these widths; full rule support still wins.
    assert shared_priority.write(source, "fixed") == (expected_generic, 0)

    def alternate(a, b):
        return ([a, 10, b], [[a, 78], [b]])

    rows = [alternate(21, 31), generic(22, 32), generic(23, 33), alternate(24, 34)]
    first = SpanGrammar.fit(rows, frequent=())
    for arm in ("fixed", "flexible"):
        assert first.write([1, 10, 2], arm) == ([[1, 78], [2]], 0)


def test_binding_matches_enumeration_with_repeated_and_overlapping_literals():
    # Independent oracle enumerates all positive width compositions instead of
    # searching for anchor occurrences. Check both fixed ends and empty ends.
    for blocks in [
        ((), ()),
        ((1,), ()),
        ((), (0,)),
        ((1,), (1, 0), (0,)),
        ((), (0, 0), ()),
        ((), (1,), (1,), ()),
        ((0,), (1,), (0,), ()),
    ]:
        k = len(blocks) - 1
        literal_count = sum(map(len, blocks))
        for size in range(8):
            for source in product(range(2), repeat=size):
                parses = []
                free = size - literal_count
                for splits in combinations(range(1, free), k - 1):
                    if free < k:
                        continue
                    cuts = (0, *splits, free)
                    at, spans, rebuilt = 0, [], []
                    for i, block in enumerate(blocks[:-1]):
                        rebuilt.extend(block)
                        at += len(block)
                        width = cuts[i + 1] - cuts[i]
                        spans.append(source[at : at + width])
                        rebuilt.extend(spans[-1])
                        at += width
                    if tuple(rebuilt) + blocks[-1] == source:
                        parses.append(tuple(spans))
                assert _unique_binding(blocks, source, _positions(source)) == (
                    parses[0] if len(parses) == 1 else None
                )


def test_invalid_inputs_and_checkpoint_reference(tmp_path):
    with pytest.raises(ValueError, match="two nonempty"):
        SpanGrammar.fit([([1, 2], [[1], []])])
    g = SpanGrammar.fit([flipped([1], [2]), flipped([3], [4])], frequent=())
    with pytest.raises(ValueError, match="arm"):
        g.write([1, 10, 2], "other")
    path = tmp_path / "state.json"
    g.save(path)
    data = json.loads(path.read_bytes())
    data["rules"][0]["groups"][0][0] = [42]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid span grammar rule"):
        SpanGrammar.load(path)
