from collections import Counter
from types import SimpleNamespace
import gzip
import json

import numpy as np
import pytest

from ilm.visual_lm import obimd_pair_writer as writer
from ilm.visual_lm.oracle_radical_counts import RadicalCounts, dictionary_radicals
from scripts import freeze_obimd_pairs as freeze
from scripts.etym import obimd_gap_data as data


def test_native_release_rejects_changed_exemplar():
    bank = {"a": b"\x03" * 512, "b": b"\x05" * 512}
    answer = writer.summarize([(0, np.array([[0.4, 0.3], [0.2, 0.1]]))], list(bank))
    answer.update(png=data.reply([bank["a"], bank["a"]]), mask=1, mode="learned")
    freeze.check_answer(answer, bank, 1, "learned")
    answer["png"] = data.reply([bank["b"], bank["a"]])
    with pytest.raises(ValueError, match="exemplar"):
        freeze.check_answer(answer, bank, 1, "learned")


def test_exchange_uses_next_distinct_piece_with_same_gap():
    def row(idx, piece, mask, donor):
        return dict(
            id=idx,
            piece=piece,
            length=6,
            mask=mask,
            donor_id=donor,
            arms={"learned": {"source": idx}},
        )

    rows = [
        row("a", "I", 1, "c"),
        row("b", "I", 1, "c"),
        row("c", "II", 1, "a"),
        row("d", "III", 2, None),
    ]
    freeze.exchange(rows)
    assert [r["arms"]["exchanged"] for r in rows] == [
        {"source": "c"},
        {"source": "c"},
        {"source": "a"},
        None,
    ]
    rows[1]["donor_id"] = "a"
    with pytest.raises(ValueError, match="donor"):
        freeze.exchange(rows)


def test_graph_smoothing_and_saved_state(tmp_path):
    def line(text):
        return SimpleNamespace(
            labels=list(text), readings=list(text), bits=[b"x"] * len(text)
        )

    groups = [line("AXYR"), line("BZWR"), line("CXYQ")]
    model = RadicalCounts.fit(groups, set("XYZW"), {"A": "one", "B": "two", "C": "one"})
    assert model.pairs == (("X", "Y"), ("Z", "W"))
    assert model.base_counts == [2, 1]
    assert Counter(model.maps["authentic"].values()) == Counter(
        model.maps["permuted"].values()
    )
    prior = np.array([2 / 3, 1 / 3])
    # Two A/C observations support XY in the same radical. Only A is the exact left neighbour.
    left = (np.array([1, 0]) + 8 * (np.array([2, 0]) + 8 * prior) / 10) / 9
    right = (np.array([1, 1]) + 8 * prior) / 10
    expected = (np.array([1, 0]) + 8 * (left + right) / 2) / 9
    path = tmp_path / "counts.gz"
    model.save(path)
    for loaded in (model, RadicalCounts.load(path)):
        np.testing.assert_allclose(loaded.distribution("A", "R", "authentic"), expected)
        np.testing.assert_allclose(loaded.distribution(None, None, "authentic"), prior)
        for grouping in loaded.maps:
            assert loaded.distribution("A", "R", grouping).sum() == pytest.approx(1)


def test_only_unique_dictionary_radicals(tmp_path):
    p = tmp_path / "d.gz"
    with gzip.open(p, "wt") as f:
        for char, radical in [
            ("A", "X"),
            ("A", "X"),
            ("B", "X"),
            ("B", "Y"),
            ("C", ""),
        ]:
            f.write(json.dumps(dict(char=char, radical=radical)) + "\n")
    assert dictionary_radicals(p) == {"A": "X"}
