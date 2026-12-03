import pytest

from scripts import assess_visual_usage_planner as ev


def vote(**updates):
    return dict(
        {
            "id": "v",
            "fidelity": "supported",
            "specific": "yes",
            "complete": "yes",
            "grammatical": "yes",
            "unsupported": "no",
            "partial_cue": "yes",
            "ambiguous": "no",
            "sense_zh": "含義",
            "cue": "字",
            "reason": "usage witness",
        },
        **updates,
    )


def test_partial_or_ungrammatical_gloss_cannot_earn_whole():
    assert ev.visible_whole(vote())
    for field, val in (
        ("fidelity", "possible"),
        ("specific", "no"),
        ("complete", "no"),
        ("grammatical", "no"),
        ("unsupported", "indeterminate"),
    ):
        assert not ev.visible_whole(vote(**{field: val}))
    with pytest.raises(ValueError, match="cue"):
        ev.check_vote(vote(cue="無"), {"id": "c", "example": "漢字"})


def test_one_card_can_represent_many_arms_but_each_query_counts_once():
    rows = []
    pix = {"answer": ("z",), "other": ("y",)}
    texts = {}
    votes = {}
    for i in range(24):
        h = str(i)
        q = []
        for j in range(2):
            uid = f"{h}/{j}"
            texts[h, uid] = ("字", "句")
            arms = {
                a: dict(
                    png="answer" if a != "exchanged" else "other",
                    length=1,
                    stop="cap" if a == "prior" else "eos",
                )
                for a in ev.ARMS
            }
            q.append(dict(id=uid, png=uid, arms=arms))
            for a in ev.ARMS:
                ok = a in ("planned", "prior") or (a == "retrieval" and j == 0)
                votes[h, uid, a] = vote(fidelity="supported" if ok else "incompatible")
        rows.append(dict(id=h, head=h, examples=q))
    roster = {"panel": [dict(id=c["id"]) for c in rows]}
    cards, mapping, _ = ev.make_packet(
        rows, pix, roster, {"z": ("z",), "y": ("y",)}, texts, b"fixture"
    )
    assert len(cards) == len(mapping) == 96
    assert all("arms" not in v and "position" not in v for v in cards)
    assert sum(len(v["arms"]) for v in mapping.values()) == 192
    result, joined = ev.score_semantics(rows, votes, roster)
    assert result["passed"] and len(joined) == 192
    assert result["arms"]["prior"]["counts"]["visible_whole"] == 48
    assert result["arms"]["prior"]["whole"] == 0
    assert result["paired"]["retrieval"]["usage_gains"] == 24
    assert result["paired"]["retrieval"]["gains"] == 24
    assert "first_loss_to_retrieval" not in result["specimens"]
    for k in votes:
        if k[2] == "retrieval":
            votes[k] = vote()
    assert not ev.score_semantics(rows, votes, roster)[0]["passed"]
