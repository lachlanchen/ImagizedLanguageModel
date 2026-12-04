import pytest

from scripts import review_visual_word_translation as review
from scripts import score_visual_word_translation as score


def bank():
    runs = ((), ("a",), ("b",))
    return score.Bank(runs, set(runs), 3, 2)


def test_gaps_canonical_address_and_zero_gap_physical_word():
    white = score.WHITE
    assert score.segments((white, "a", white, white, "b", white)) == (
        [("a",), ("b",)],
        [1, 2, 1],
    )
    c = score.coverage(("a", "b"), bank())
    assert c["unknown_positions"] == [0] and not c["fully_addressed"]
    stage = dict(
        word_ids=[1, 2, 0],
        gaps=[0, 0, 1],
        confidence=[0.0, 0.0, 0.0],
        active=[True] * 3,
        commits=[0, 1, 2],
        **{"pass": 1},
    )
    ans = dict(
        predicted_words=2,
        passes=1,
        word_ids=[1, 2, 0],
        gaps=[0, 0, 1],
        trace=[stage],
        length=3,
        stop="eos",
    )
    score.trace(ans, ("a", "b", white), bank(), 1)


def test_early_eos_and_exhaustion_are_distinct():
    stage = dict(
        word_ids=[0, 2],
        gaps=[0, 0],
        confidence=[-1.0, 0.0],
        active=[True, True],
        commits=[1, 0],
        **{"pass": 1},
    )
    ans = dict(
        predicted_words=1,
        passes=1,
        word_ids=[0, 2],
        gaps=[0, 0],
        trace=[stage],
        length=0,
        stop="eos",
    )
    score.trace(ans, (), bank(), 1)
    stage["word_ids"][0] = 1
    ans.update(word_ids=[1, 2], length=2, stop="no_eos")
    score.trace(ans, ("a", "b"), bank(), 1)
    ans["stop"] = "eos"
    with pytest.raises(ValueError, match="output replay"):
        score.trace(ans, ("a", "b"), bank(), 1)


def test_strict_unavailable_ties_and_calibrated_assignment():
    def sc(vals):
        return [dict(score=v if v is not None else -4, strict_score=v) for v in vals]

    board = dict(
        head_scores=sc([None, -1]),
        examples=[dict(scores=sc([None, -1])), dict(scores=sc([None, -1.2]))],
    )
    tally = score.diagnostic(board, [0, 1], "genuine", "strict_score")
    assert tally["calibrated"]["choices"] == [1, 1] and tally["calibrated"]["D"] is None
    assert score.hard_choice([None, None]) == 0 and score.hard_choice([0, 0]) == 0
    board.update(
        head_scores=sc([-5, -2]),
        examples=[dict(scores=sc([-4, -2])), dict(scores=sc([-5, -1]))],
    )
    tally = score.diagnostic(board, [0, 1], "genuine", "score")
    assert (
        tally["calibrated"]["both"]
        and tally["calibrated"]["D"] == tally["conditional"]["D"] == 2
    )
    assert tally["exchange_calibrated"]["individual"] == 0


def test_permuted_contrast_is_descriptive():
    c = dict(
        id="i",
        domain="sample",
        arms={arm: dict(png="x", length=1, stop="eos") for arm in score.ARMS},
    )
    votes = {}
    for arm in score.ARMS:
        votes["i", arm] = dict(
            id=arm,
            fidelity="supported",
            complete="yes",
            specific="yes",
            grammatical="yes",
            omission="no",
            unsupported="no" if arm in ("four_step", "permuted_ink") else "yes",
            ambiguous="no",
            partial="yes",
        )
    r, _ = review.summarize([c], votes)
    assert r["passed"] and r["paired"]["permuted_ink"]["all"]["gains"] == 0
