import json
from unittest.mock import patch

import pytest

from scripts.etym import tla_carrier_word_data as data
from scripts.qualify_tla_carrier_words import classify, describe, lemma_key


def line(key, text, carrier, surface, *, premium=False, incomplete=False):
    return dict(
        id=key,
        text_id=text,
        source_sha256=surface,
        carriers=[carrier],
        member="m",
        png_sha256=surface,
        words=[{}],
        source=(("sign",),),
        faults=["missing"] if incomplete else [],
        premium_hits={"normalized": ["old"] if premium else [], "native": []},
    )


def test_link_before_exclusion_and_word_key_disagreement():
    cases = [
        line("a", "book", "A", "same"),
        line("b", "other", "B", "same"),
        line("c", "other", "B", "diff", premium=True),
        line("d", "fresh", "D", "new"),
    ]
    gold = {k: [{"lemma_id": v}] for k, v in zip("abcd", ["L", "M", "L", "K"])}
    groups = classify(cases, gold)
    assert groups == classify(list(reversed(cases)), gold)
    (old,) = [g for g in groups if g["split"] == "excluded"]
    assert old["ids"] == ["a", "b", "c"] and old["exclusion"] == ["premium"]
    (fresh,) = [g for g in groups if g["split"] == "dev"]
    assert fresh["ids"] == ["d"]
    for r in cases:
        r["component"] = next(g["component"] for g in groups if r["id"] in g["ids"])
    report = describe(cases, gold, (set(), {"K"}, set()))
    assert report["occurrences"]["nonfit_lemma"] == 3
    assert report["unique_positions"]["nonfit_lemma"] == 1
    assert report["unique_positions"]["multiple_recorded_ids"] == 1


def test_unknown_lemma_type_and_missing_path():
    assert [lemma_key(v) for v in (None, False, "", " ", {}, 2, "02", "BTS-1")] == [
        None,
        None,
        None,
        None,
        None,
        "2",
        "02",
        "BTS-1",
    ]
    (g,) = classify(
        [line("a", "t", "C", "s", incomplete=True)], {"a": [{"lemma_id": "L"}]}
    )
    assert g["exclusion"] == ["ancestry"]


def test_failed_population_refuses_before_opening_either_label_store(tmp_path):
    p = tmp_path / "qualification.json"
    p.write_text(json.dumps({"eligible": False}))
    with patch.object(data, "RECEIPT", p), pytest.raises(
        ValueError, match="failed prospective"
    ):
        list(
            data.references(
                "dev", freeze_path=tmp_path / "missing", freeze_sha256="absent"
            )
        )
