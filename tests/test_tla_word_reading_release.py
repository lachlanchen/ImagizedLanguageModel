import pytest

from scripts.freeze_tla_word_reading import note_exchange
from scripts.score_tla_reading_information import lemma_probs, reduce_group


def test_donor_is_same_crop_in_a_different_line():
    words = [
        dict(
            id=i,
            focal_png="crop",
            position=0,
            donor_position=0,
            donor_id=mate,
            arms={"context": {"label": i}},
        )
        for i, mate in (("a", "b"), ("b", "a"))
    ]
    rows = [dict(source=i, words=[w]) for i, w in zip(("line-a", "line-b"), words)]
    note_exchange(rows)
    assert words[0]["arms"]["exchanged"] == {"label": "b"}
    words[1]["focal_png"] = "other"
    with pytest.raises(ValueError):
        note_exchange(rows)


def test_probabilities_and_group_coverage():
    with pytest.raises(ValueError):
        lemma_probs(dict(marginals={"lemma_id": [["a", 0.7], ["a", 0.3]]}))
    assert lemma_probs(None) is None
    r = [dict(bits=dict(context=1.0, focal=3.0), component="big")] * 3
    r.extend(
        [
            dict(bits=dict(context=1.0, focal=0.0), component="small"),
            dict(bits=dict(context=None, focal=None), component="small"),
        ]
    )
    s = reduce_group(r, ["context", "focal"], True)
    assert (s["eligible"], s["finite"]) == (5, 4)
    assert s["focal_minus_context"]["equal_word"] == 1.25
    assert s["focal_minus_context"]["equal_component"] == 0.5
