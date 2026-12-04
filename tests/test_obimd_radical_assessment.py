from collections import Counter
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from ilm.visual_lm.oracle_radical_counts import RadicalCounts
from scripts import score_obimd_radical_groups as score
from scripts.etym import obimd_gap_data as data
from scripts import score_obimd_sign_pair as primary


PAIRS = [("a", "a"), ("a", "b"), ("b", "a")]
BANK = {"a": bytes([128]) + bytes(511), "b": bytes([1]) + bytes(511)}


def table():
    left = {("a",): Counter({0: 3, 2: 1}), ("b",): Counter({1: 2})}
    right = {("b",): Counter({0: 3, 1: 2}), ("a",): Counter({2: 1})}
    both = {
        ("a", "b"): Counter({0: 3}),
        ("a", "a"): Counter({2: 1}),
        ("b", "b"): Counter({1: 2}),
    }
    return RadicalCounts(
        PAIRS,
        [3, 2, 1],
        [left, right, both],
        {"a": "R", "b": "S", "c": "R"},
        Counter(a=6, b=5, c=4),
    )


def test_rational_winners_and_probability_at_every_candidate():
    graph = table()
    replay = score.Replay(graph)
    for side in [("a", "b"), ("c", "c"), ("missing", "b"), ("missing", "other")]:
        for arm in score.ARMS:
            expected = graph.distribution(*side, arm)
            for i, p in enumerate(PAIRS):
                best, maximum, prob, active = replay.score(arm, side, p)
                assert prob == pytest.approx(expected[i], rel=1e-14)
                assert best == PAIRS[np.argmax(expected)]
                assert maximum == (best == p)
                if arm == "identity":
                    assert active == [False, False]
    # Only c's radical has observations. No c exact neighbour count exists.
    prior = [Fraction(n, 6) for n in [3, 2, 1]]
    left = 4 + 8
    right = 1 + 8
    expected = ((3 + 8 * prior[0]) / left + 8 * prior[0] / right) / 2
    assert replay.score("authentic", ("c", "c"), PAIRS[0])[2] == float(expected)


def test_ties_and_missing_radicals_do_not_receive_backoff_credit():
    graph = RadicalCounts(PAIRS, [2, 2, 2], [{}, {}, {}], {"a": "unused"}, Counter(a=1))
    winner, maximum, prob, active = score.Replay(graph).score(
        "authentic", ("a", "a"), PAIRS[-1]
    )
    assert maximum and winner == PAIRS[0] and prob == 1 / 3
    assert active == [False, False]


def test_pixels_and_edition_label_are_separate():
    bank = dict(BANK, alias=BANK["a"])
    raw = data.reply([bank["a"], bank["b"]])
    score.check_pixels(raw, ("alias", "b"), bank)
    with pytest.raises(ValueError):
        score.check_pixels(raw, ("b", "a"), bank)
    r = dict(id="x", mask=1, length=4, arms={"authentic": dict(labels=["alias", "b"])})
    ref = SimpleNamespace(
        id="x",
        mask_start=1,
        labels=("c", "a", "b", "a"),
        targets=("a", "b"),
        target_bits=(bank["a"], bank["b"]),
    )
    score.attach(r, ref, {("a", "b")}, score.Replay(table()), bank)
    assert r["seen_in_graph"] and r["seen_in_train"]
    assert r["arms"]["authentic"]["same_original_crop"] == [True, True]
    assert not r["arms"]["authentic"]["correct"]
    ref.targets = ("b", "b")
    with pytest.raises(ValueError):
        score.attach(r, ref, set(), score.Replay(table()), bank)


def test_bigrams_outside_observed_graph_keep_full_denominator():
    r = dict(id="x", mask=1, length=4, arms={"identity": dict(labels=["a", "a"])})
    ref = SimpleNamespace(
        id="x",
        mask_start=1,
        labels=("a", "b", "b", "c"),
        targets=("b", "b"),
        target_bits=(BANK["b"], BANK["b"]),
    )
    score.attach(r, ref, {("b", "b")}, score.Replay(table()), BANK)
    assert not r["seen_in_graph"] and r["seen_in_train"] and r["oov_signs"] == 0
    assert r["edition_radicals"] == ["R", "R"]


def test_bootstrap_resamples_complete_pieces_and_keeps_paired_directions():
    def row(piece, a, b):
        return dict(piece=piece, arms={"a": dict(correct=a), "b": dict(correct=b)})

    rows = [row("B", True, False)] * 3 + [row("A", False, True)]
    result = score.compare(rows, "a", "b")
    assert result["counts"] == dict(gains=3, losses=1, common=0, neither=0)
    assert result["delta"] == 0 and result["interval"] == [-1, 1]
    assert result == score.compare(list(reversed(rows)), "a", "b")
    assert score.compare([], "a", "b")["interval"] is None
    one = score.compare([row("A", True, False)], "a", "b")
    assert one["interval"] == [1, 1]


def test_bad_external_sha_fails_before_reference_access(tmp_path, monkeypatch):
    fake = tmp_path / "freeze.json"
    fake.write_text("{}")
    monkeypatch.setattr(primary, "FREEZE", fake)
    monkeypatch.setattr(
        data, "references", lambda *a, **kw: pytest.fail("early reference access")
    )
    with pytest.raises(ValueError):
        score.score("0" * 64, tmp_path / "results")
    assert not (tmp_path / "results").exists()
