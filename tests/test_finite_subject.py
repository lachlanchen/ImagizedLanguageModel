from fractions import Fraction
from itertools import product

import pytest

from ilm.visual_lm.finite_subject import FiniteSubject


def cell(i):
    return i.to_bytes(1024, "big")


@pytest.fixture
def model():
    # Word 3 aliases word 0 optically. Together they reach the threshold of three.
    tiles = [cell(i) for i in (0, 1, 2, 3, 0)]
    words = [[0, 1], [2, 0, 1], [3], [4, 1], [1]]
    rows = [
        dict(w=[0, 1, 2], upos=["X", "X", "X"], subject=0, finite=1),
        dict(w=[1, 3], upos=["X", "X"], subject=1, finite=0),
        dict(w=[0, 2, 4], upos=["X", "Y", "X"], subject=0, finite=0),
    ]
    return FiniteSubject.fit(rows, words, tiles)


# Hand-counted paths: subject-finite-neutral, finite-subject, both-Y-neutral.
# State order: X-neutral, X-subject, X-finite, X-both, Y-neutral, boundary.
EDGES = [
    [0, 0, 0, 0, 0, 2],
    [0, 0, 1, 0, 0, 1],
    [1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0],
]
# Symbols: whole 01, suffix 01, one-cell suffix 3, one-cell suffix 1, unknown.
EMISSIONS = [
    [0, 0, 1, 1, 0],
    [2, 0, 0, 0, 0],
    [0, 2, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0],
]


def exhaustive(symbols, ordered):
    def smoothed(counts, denominator):
        return [
            Fraction(denominator * c + 1, denominator * sum(counts) + len(counts))
            for c in counts
        ]

    edges = EDGES if ordered else [[2, 2, 2, 1, 1, 3]] * 6
    transitions = [smoothed(row, 4) for row in edges]
    emissions = [smoothed(row, 10) for row in EMISSIONS]
    total = both = 0
    for path in product(range(5), repeat=len(symbols)):
        previous, weight = 5, 1
        for state, symbol in zip(path, symbols):
            weight *= transitions[previous][state] * emissions[state][symbol]
            previous = state
        weight *= transitions[previous][5]
        total += weight
        if (1 in path or 3 in path) and (2 in path or 3 in path):
            both += weight
    return float(both / total)


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize(
    ("images", "symbols"),
    [
        ([], []),
        ([(0, 1)], [0]),
        ([(2, 0, 1), (0, 1)], [1, 0]),
        ([(3,), (99, 0, 1), (1,)], [2, 1, 3]),
        ([(0, 1), (99, 1), (99,), (3,)], [0, 4, 4, 2]),
    ],
)
def test_posterior_against_exhaustive_paths(model, ordered, images, symbols):
    clause = [b"".join(map(cell, word)) for word in images]
    assert model.posterior(clause, ordered) == pytest.approx(
        exhaustive(symbols, ordered), rel=1e-14, abs=0
    )


def test_reversal(model):
    clause = [cell(0) + cell(1), cell(3), cell(99)]
    assert model.posterior(clause, False) == model.posterior(clause[::-1], False)
    assert model.posterior(clause, True) < model.posterior(clause[::-1], True)


def test_optical_archive_round_trip(model, tmp_path):
    path = tmp_path / "reader"
    model.save(path)
    restored = FiniteSubject.load(path)
    # Novel leading cell with a known suffix, novel suffix, and a frequent whole image.
    clause = [cell(151) + cell(0) + cell(1), cell(152), cell(0) + cell(1)]
    for ordered in (True, False):
        assert restored.posterior(clause, ordered) == model.posterior(clause, ordered)


def test_long_clause_stays_normalized():
    row = dict(w=[0, 1], upos=["NOUN", "VERB"], subject=0, finite=1)
    model = FiniteSubject.fit([row] * 80, [[0], [1]], [cell(0), cell(1)])
    clause = [cell(0)] * 3000
    # Under pooled transitions, each word independently selects subject or finite.
    p_subject = 80.1 / 80.2
    expected = 1 - p_subject ** len(clause) - (1 - p_subject) ** len(clause)
    assert model.posterior(clause, False) == pytest.approx(expected, rel=1e-13)
    assert 0.99 < model.posterior(clause, True) <= 1.0
