"""Compare the published interval scanner with direct finite construction."""

from itertools import product

from scripts.measure_usage_planner_capacity import constructions


def test_every_construction_and_conditional_restriction():
    surfaces = [s for n in range(3) for s in product((0, 1), repeat=n)]
    words = {w: i for i, w in enumerate(surfaces[1:])}
    frames = {f: i for i, f in enumerate(product(surfaces, repeat=2))}
    generated = {}
    for w, wi in words.items():
        for (left, right), fi in frames.items():
            target = left + w + right
            generated.setdefault(target, []).append(
                (wi, fi, len(left), len(left) + len(w))
            )
    for n in range(8):
        for t in product((0, 1), repeat=n):
            expected = sorted(generated.get(t, ()), key=lambda hit: hit[2:])
            assert list(constructions(t, words, frames)) == expected
            for word, wi in words.items():
                fixed = [hit for hit in expected if hit[0] == wi]
                assert list(constructions(t, {word: wi}, frames)) == fixed


def test_distinct_repeated_word_addresses_and_empty_inventories():
    word = (3,)
    target = word + word
    frames = {((), word): 4, (word, ()): 7}
    assert list(constructions(target, {word: 5}, frames)) == [
        (5, 4, 0, 1),
        (5, 7, 1, 2),
    ]
    assert not list(constructions((), {word: 5}, frames))
    assert not list(constructions(target, {}, frames))
    assert not list(constructions(target, {word: 5}, {}))
