from fractions import Fraction

import pytest

from scripts.verify_seal_radical_mass import Bank, enumerate_routes, sparse_mass, template


def make_bank(rows):
    return Bank.from_rows(dict(radical=r, gloss=g) for r, g in rows)


def compare(bank, q):
    dense, denominator = enumerate_routes(bank, q)
    sparse = sparse_mass(bank, q)
    full = sparse.expanded()
    assert sum(dense.values()) == denominator
    assert sum(full.values()) == sparse.denominator
    assert dense.keys() == full.keys()
    for text in full:
        assert dense[text] * sparse.denominator == full[text] * denominator
    top = max(dense.values())
    assert sparse.modes() == sorted((t for t, v in dense.items() if v == top), key=str.encode)
    return {t: Fraction(v, denominator) for t, v in dense.items()}


def test_every_occurrence_only_in_body():
    assert template("也", "也也也") == "\0\0也"
    assert template("木", "木人木也") == "\0人\0也"
    assert template("部首", "部首也") == "部首也"


def test_variable_literal_and_variable_variable_collisions():
    bank = make_bank([("水", "水木也"), ("日", "木日也"), ("石", "木木也"), ("木", "人也")])
    masses = compare(bank, {"木": 1, "水": 0})
    # Each of the three colliding templates contributes (8/4)/9.
    assert masses == {"木木也": Fraction(2, 3), "人也": Fraction(1, 3)}


def test_heaviest_single_route_misses_pooled_map():
    rows = [(r, r + "也") for r in ("水", "木") for _ in range(3)]
    rows += [(r, "同也") for r in ("水", "木") for _ in range(2)]
    masses = compare(make_bank(rows), {"木": 0.5, "水": 0.5})
    assert masses == {"同也": Fraction(2, 5), "木也": Fraction(3, 10), "水也": Fraction(3, 10)}
    # The routes for 同也 are each 1/5.
    assert Fraction(1, 5) < Fraction(3, 10) < masses["同也"]


def test_utf8_ties_and_largest_untouched_literal():
    bank = make_bank([("木", "木也"), ("水", "水也")])
    compare(bank, {"木": 3, "水": 3})
    assert sparse_mass(bank, {"木": 1, "水": 1}).modes() == ["木也", "水也"]
    # Only the first radical is active. Two literal priors share the unseen maximum.
    bank = make_bank([("木", "木也")] + [("火", g) for _ in range(40) for g in ("月也", "日也")])
    compare(bank, {"木": 0.3})
    assert sparse_mass(bank, {"木": 0.3}).modes() == ["日也", "月也"]


def test_invalid_radical_probabilities():
    bank = make_bank([("木", "木也")])
    for q in ({"木": -1}, {"木": 0}, {"火": 1}):
        with pytest.raises(ValueError):
            enumerate_routes(bank, q)
