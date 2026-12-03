"""Regression checks for masking coverage, binary votes and matched thresholds."""

import pytest

from scripts.score_fresh_discourse_origins import ballots_by_id, summarize


def test_ballot_coverage_and_types():
    row = dict(
        id="opaque",
        naming_fact=True,
        two_grammatical=False,
        unsupported=False,
        reason="A fragment.",
    )
    assert ballots_by_id(dict(ballots=[row]), {"opaque"}) == {"opaque": row}
    for rows in (
        [],
        [row, row],
        [dict(row, unsupported=0)],
        [dict(row, id="foreign")],
        [dict(row, reason="")],
    ):
        with pytest.raises(ValueError):
            ballots_by_id(dict(ballots=rows), {"opaque"})


def test_learned_termination_and_content_gates_use_same_pages():
    cases = {}
    for i in range(24):

        def response(fact, grammatical, stopped, strict):
            return dict(
                naming_fact=fact,
                two_grammatical=grammatical,
                unsupported=False,
                content=fact and grammatical,
                structured=stopped,
                stopped=stopped,
                strict=strict,
            )

        cases[i] = dict(
            reader=response(True, True, None, None),
            native=response(True, True, False, False),
            detached=response(i < 20, i < 12, True, i < 12),
        )
    score = summarize(cases)
    assert score["advances"]
    assert "strict" not in score["counts"]["reader"]
    assert score["paired"]["native_to_detached"]["strict"] == dict(
        gained=12, lost=0, both=0, neither=12
    )
    assert score["paired"]["reader_to_detached"]["naming_fact"]["lost"] == 4
    cases[0]["detached"].update(strict=False, stopped=False, structured=False)
    assert not summarize(cases)["advances"]
