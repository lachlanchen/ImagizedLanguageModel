"""Check the singleton-mode theorem on synthetic training rows and the actual serving ABI."""

from fractions import Fraction
from itertools import product

import numpy as np

from ilm import compact_seal_writer as serving
from ilm.seal_radical_writer import Writer
from scripts.verify_seal_radical_mass import Bank, enumerate_routes


def setup_models(pairs):
    rows = [dict(id=i, radical=r, gloss=g) for i, (r, g) in enumerate(pairs)]
    return Bank.from_rows(rows), Writer(rows), serving.Shortlist(rows, serving.compile_routes(rows))


def verify_modes(bank, full, compact, weights):
    numerators, denominator = enumerate_routes(bank, weights)
    best = max(numerators.values())
    winners = {g for g, n in numerators.items() if n == best}
    compact_best = max(numerators[g] for g in compact.surfaces)
    assert compact_best == best
    assert {g for g in compact.surfaces if numerators[g] == compact_best} == winners
    q = np.array([float(weights.get(r, 0)) for r in full.radicals])
    record = compact.mode(q)
    assert record == serving.exhaustive_mode(full, q)
    return winners, record, Fraction(best, denominator)


def test_two_novel_singletons_tie_at_the_global_maximum():
    bank, full, compact = setup_models([("木", "共也")] + [("水", "水東也")] * 20
                                       + [("水", "水西也")] * 20 + [("水", "水北也")])
    winners, record, mass = verify_modes(bank, full, compact, {"木": 1})
    assert winners == {"木東也", "木西也"} and mass == Fraction(8 * 20, 42 * 9)
    assert record["gloss"] == min(winners, key=str.encode)
    assert record["fit_count"] == 0
    assert "木北也" in full.surfaces and "木北也" not in compact.surfaces


def test_two_variable_routes_pooled_into_a_novel_winning_text():
    bank, full, compact = setup_models([("木", "風也")] + [("水", "水木也")] * 6
                                       + [("日", "木日也")] * 6 + [("金", "金禾也")] * 10)
    winners, record, mass = verify_modes(bank, full, compact, {"木": 1})
    assert winners == {"木木也"} and record["fit_count"] == 0
    assert mass == Fraction(8 * 12, 23 * 9)
    assert len(compact.slot_routes["木木也"]) == 2
    assert all(bank.prior[t] == 6 for _, t in compact.slot_routes["木木也"])
    assert bank.prior["\0禾也"] == 10  # Each individual collision route would lose.


def test_full_tie_sets_on_a_grid_with_observed_literal_aliases():
    bank, full, compact = setup_models([("木", "木風也"), ("木", "月也"), ("水", "水風也"),
                                       ("水", "大水也"), ("火", "木風也"), ("火", "火火也")])
    assert "木風也" in compact.surfaces
    for integer_weights in product(range(5), repeat=3):
        if sum(integer_weights) == 4:
            weights = {r: Fraction(n, 4) for r, n in zip(full.radicals, integer_weights)}
            verify_modes(bank, full, compact, weights)


def test_rounded_runner_up_triggers_exhaustive_recovery(monkeypatch):
    # With N=12 and n(木)=1, q(木)=9η yields backoff=8η, where η is the least
    # positive binary64. Counts 1 and 2 then both round to a positive mass η.
    _, full, compact = setup_models([("木", "文也"), ("水", "水東也"), ("水", "水東也"),
                                     ("水", "水西也")] + [("水", "天也")] * 8)
    tiny = np.nextafter(0.0, 1.0)
    actual = serving.exhaustive_mode
    calls = []

    def trace(writer, q):
        calls.append(True)
        return actual(writer, q)

    monkeypatch.setattr(serving, "exhaustive_mode", trace)
    for wood, fallback in ((0.0, False), (tiny, False), (9 * tiny, True)):
        q = np.array([wood if r == "木" else 1.0 for r in full.radicals])
        dense = full.distribution(q)
        upper, lower = (dense[full.index[g]] for g in ("木東也", "木西也"))
        assert upper == lower == (tiny if fallback else 0)
        calls.clear()
        assert compact.mode(q) == actual(full, q)
        assert bool(calls) == fallback
