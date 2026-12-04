from itertools import product

import numpy as np
import pytest

from scripts.evaluate_ordered_translation_candidates import Counts, chunks, laws


def canonical(alphabet):
    glyphs = range(1, alphabet)
    for n in range(4):
        yield from (bytes((*seq, 0)) for seq in product(glyphs, repeat=n))
    yield from (bytes(seq) for seq in product(glyphs, repeat=4))


def test_exact_eos_mass_mode_and_conditional_greedy():
    base = np.array([[0.35, 0.40, 0.25]] * 4)
    counts = np.array([3, 7, 5])
    candidates = (bytes([0]), bytes([1, 2, 0]), bytes([2, 1, 2, 1]))
    prior = np.array([[0.2, 0.5, 0.3]] * 4)
    arms = laws(candidates, counts, base, prior)
    outcomes = list(canonical(3))
    assert max(outcomes, key=arms["neural"].mass) == bytes([0])
    assert arms["neural"].mass(bytes([0])) == pytest.approx(0.35)
    assert arms["neural"].greedy() == bytes([1] * 4)
    for arm in arms.values():
        masses = {p: arm.mass(p) for p in outcomes}
        assert sum(masses.values()) == pytest.approx(1)
        prefix = b""
        for _ in range(4):
            k = max(
                range(3),
                key=lambda j: sum(
                    v for p, v in masses.items() if p.startswith(prefix + bytes([j]))
                ),
            )
            prefix += bytes([k])
            if k == 0:
                break
        assert prefix == arm.greedy()
    outside = bytes([2, 0])
    assert arms["joined"].mass(outside) == pytest.approx(
        0.25 * arms["neural"].mass(outside)
    )


def test_backoff_boundaries_and_top64():
    # No suffix can include a non-aligned continuation across a sentence boundary.
    table = Counts([bytes([1, 2, 3, 4, 5])] * 3 + [bytes([9, 8, 3, 4, 6])], 10)
    assert table.lookup(bytes([1, 2, 3, 4]))[0:2] == (4, (bytes([5, 0]),))
    assert table.lookup(bytes([9, 7, 3, 4]))[0] == 2
    assert table.lookup(bytes([9, 7, 2, 4]))[0] == 1
    assert table.lookup(bytes([9, 7, 2, 7]))[0] == 0
    assert chunks(bytes([4] * 4)) == [bytes([4] * 4), bytes([0])]
    many = Counts([bytes([i]) for i in range(1, 70)], 70)
    assert many.lookup(b"")[1] == tuple(bytes([i, 0]) for i in range(1, 65))
