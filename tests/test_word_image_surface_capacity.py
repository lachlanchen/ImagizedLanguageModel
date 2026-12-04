from itertools import product

from scripts.trace_word_image_capacity import Surface, WHITE, draw_witness


def test_every_physical_string_matches_exhaustive_slot_enumeration():
    runs = ((), ("a",), ("b",), ("a", "b"))
    vocabulary = {w: i for i, w in enumerate(runs) if i}
    actions = list(product(range(len(runs)), range(2)))
    for slots in (1, 2, 3):
        for fixed in ({}, {0: (0, 1)}, {slots - 1: (2, 0)}):
            attainable = set()
            for row in product(actions, repeat=slots):
                if all(row[i] == v for i, v in fixed.items()) and any(
                    w == 0 for w, g in row
                ):
                    attainable.add(draw_witness(row, runs))
            for length in range(5):
                for target in product(("a", "b", WHITE), repeat=length):
                    path = Surface(target, vocabulary, 1).witness(slots, fixed)
                    assert (path is not None) == (target in attainable)
                    if path is not None:
                        assert draw_witness(path, runs) == target


def test_unlisted_compound_and_irrelevant_late_commitments():
    runs = ((), ("a",), ("b",))
    surf = Surface(("a", "b"), {r: i for i, r in enumerate(runs) if i}, 0)
    assert surf.witness(2, {}) is None
    path = surf.witness(4, {3: (1, 0)})
    assert path == ((1, 0), (2, 0), (0, 0))
    assert surf.witness(4, {1: (1, 0)}) is None


def test_actual_spaces_and_last_end_at_cap():
    s = Surface((WHITE, WHITE, "x", WHITE), {("x",): 1}, 2)
    assert s.witness(2, {}) == ((1, 2), (0, 1))
    assert s.witness(2, {0: (1, 1)}) is None
    target = ("x",) * 192
    assert Surface(target, {target: 1}, 0).witness(2, {}) == ((1, 0), (0, 0))
    assert Surface(target + ("x",), {("x",): 1}, 0).witness(195, {}) is None
