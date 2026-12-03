from scripts.etym.audit_kaikki_translation_cues import sides, spans, key_pair
from scripts.etym.score_kaikki_translation_cues import grade


def test_complete_word_runs_no_partial_or_stem_and_skip_ambiguous_ink():
    text = "A cat-car r?ght carter"
    alphabet = {v: v.lower() for v in text if v.isalpha()}
    alphabet["?"] = None
    assert spans(tuple(text), alphabet, {"cat"}) == {
        "car": [(6, 9)],
        "carter": [(16, 22)],
    }


def test_independent_bilateral_exclusive_witness():
    rows = [
        dict(
            example="a",
            gloss="A",
            intersection={"rock", "same"},
            union={"rock", "same", "extra"},
        ),
        dict(
            example="b",
            gloss="B",
            intersection={"tree", "same"},
            union={"tree", "same", "rock"},
        ),
        dict(example="c", gloss="A", intersection={"stone"}, union={"stone"}),
    ]
    pairs = list(sides(rows, [0, 1, 2]))
    assert pairs == [(0, 1, [], ["tree"]), (2, 1, ["stone"], ["same", "tree"])]
    assert key_pair("a", "b") == key_pair("b", "a")


def test_grade_cue_must_be_semantic_attached_and_exclusive():
    vote = dict(
        selected=0,
        word="Stone",
        distinguishes=True,
        reason="Stone gives the material in this example.",
    )
    assert grade(vote, 0, ["stone"])["passed"]
    assert not grade(vote, 1, ["stone"])["passed"]
    assert not grade(vote, 0, ["tree"])["passed"]
    assert not grade({**vote, "distinguishes": False}, 0, ["stone"])["passed"]
