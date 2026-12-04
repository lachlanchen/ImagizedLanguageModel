import pytest

from scripts.freeze_tla_lexical_cues import counts, panel
from scripts.tla_lexical_cues import serialize, visible


def test_visible_includes_only_position_and_all_wordings():
    words = [
        {"position": 0, "dictionary": None},
        {
            "position": 1,
            "dictionary": {"wording": ["äußere Seite", "Seite"], "status": "ambiguous"},
        },
        {"position": 2, "dictionary": {"wording": [], "id": "125680"}},
    ]
    assert serialize(visible(words)) == '[[2,["äußere Seite","Seite"]]]'
    words[0]["position"] = 1
    with pytest.raises(ValueError):
        visible(words)


def test_equal_wording_after_a_lemma_change():
    r = dict(
        component="a",
        changed=False,
        words=[
            dict(
                context="1", focal="2", context_wording=["Haus"], focal_wording=["Haus"]
            )
        ],
    )
    stats = counts([r])
    assert (
        stats["different_ids"],
        stats["different_wordings"],
        stats["changed_components"],
    ) == (1, 0, 0)


def test_component_selection_and_exchange_require_distinct_eligible_components():
    rows = [
        dict(
            id=str(i),
            component=str(i // 2),
            source=str(i),
            changed=i != 3,
            context=[[1, [str(i)]]],
            focal=[],
        )
        for i in range(12)
    ]
    sel = panel("dev", rows, 6)
    assert sel == panel("dev", rows[::-1], 6)
    assert len({c["component"] for c in sel}) == 6
    assert panel("dev", rows, 7) == []
    for i, r in enumerate(sel):
        donor = sel[(i + 1) % 6]
        assert r["donor_id"] == donor["id"]
        assert r["cues"]["exchanged"] == donor["cues"]["context"]
        assert r["cues"]["none"] == []
