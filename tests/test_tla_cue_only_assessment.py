import pytest

from scripts import assess_tla_cue_only as relay


def test_omit_only_one_image_without_changing_prompt_or_recipient_request():
    request = dict(
        messages=[
            dict(role="system", content="Übersetze."),
            dict(role="user", content='[[3,["König"]]]', images=["abc"]),
        ],
        options=dict(seed=20261212),
    )
    stripped = relay.without_image(request)
    assert stripped["messages"][1] == dict(role="user", content='[[3,["König"]]]')
    assert request["messages"][1]["images"] == ["abc"]
    assert stripped["options"] == request["options"]
    with pytest.raises(KeyError):
        relay.without_image(stripped)


def test_equal_whole_counts_can_disagree_on_individual_sources():
    rows = [
        dict(id=x, component=x, corpus="late", row=i)
        for i, x in enumerate(("a", "b", "c", "d"))
    ]
    votes = {}
    for row in rows:
        for mode in relay.MODES:
            good = row["id"] in ({"a", "c"} if mode == "relay" else {"a", "d"})
            votes[row["id"], mode] = dict(
                stopped_whole=good,
                fidelity="whole" if good else "partial",
                stop="eos",
                uncertain=False,
            )
    result = relay.reduce_cases(rows, votes)
    assert result["delta"] == 0
    assert result["pairs"] == dict(common=1, gains=1, losses=1, neither=1)
    assert result["first"] == dict(first_gain="c", first_loss="d")
    assert result["interval"][0] < 0 < result["interval"][1]
