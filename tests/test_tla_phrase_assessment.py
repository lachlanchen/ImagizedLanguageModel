from types import SimpleNamespace

import pytest

from scripts import assess_tla_phrase_readings as readers
from scripts import reserve_tla_phrase_assessment as reserve
from scripts import score_tla_phrase_translation as score


def test_exclude_entire_components_and_wrap_to_next_distinct_component():
    rows = [dict(id=str(i), component=str(i // 3)) for i in range(81)]
    kept, panel = reserve.choose("dev", rows, {"0", "1"})
    assert len(kept) == 75 and len(panel) == 24
    assert not {r["component"] for r in kept} & {"0", "1"}
    assert len({r["component"] for r in kept if r["id"] in panel}) == 24
    assert [r["donor_id"] for r in kept[:3]] == ["9"] * 3
    assert kept[-1]["donor_id"] == "6"
    assert reserve.choose("dev", rows[::-1], {"0", "1"})[1] == panel
    with pytest.raises(ValueError):
        reserve.choose("dev", rows[:30], set())


def test_multiple_phrase_and_null_witness_reconstruct_original_target_slots():
    source = (("a",), (), ("b",), ("c",))
    german = (("x",), (), ("z",))
    fit = {
        "t": SimpleNamespace(
            id="t", component="T", source=(("a",), ("other",), ("c",)), target=german
        )
    }

    def edge(start, lo, hi, out_start):
        return dict(
            start=start,
            end=start + 1,
            target_ids=list(range(lo, hi)),
            out_start=out_start,
            out_end=out_start + hi - lo,
            witness=dict(
                id="t", component="T", source=[start, start + 1], target=[lo, hi]
            ),
        )

    path = [edge(0, 0, 0, 0), edge(1, 0, 2, 0), edge(2, 2, 3, 2)]
    assert score.verify_phrases(source, german, path, fit, german) == (2, 1)
    path[1]["out_end"] = 1
    with pytest.raises(ValueError):
        score.verify_phrases(source, german, path, fit, german)


def test_unchanged_fallback_and_novel_partial_are_distinct_from_a_whole_gain():
    rows = [dict(id=str(i), component=str(i), corpus="late", row=i) for i in range(3)]
    votes = {}
    for r in rows:
        for m in readers.METHODS:
            win = (m == "context" and r["id"] == "1") or (m == "ink" and r["id"] == "0")
            votes[r["id"], m] = dict(
                stopped_whole=win,
                fidelity="whole" if win else "partial",
                uncertain=False,
                stop="eos",
                composition="fallback" if r["id"] == "1" else "multiple_phrases",
                verbatim_train=r["id"] == "1",
            )
    q = readers.summarize(rows, votes)
    assert not q["passes"] and q["first"]["novel_whole"] is None
    assert q["first"]["gain_vs_ink"] == "1" and q["first"]["loss_vs_ink"] == "0"
    assert q["paired"]["ink"]["counts"] == dict(gains=1, losses=1, common=0, neither=1)
    assert q["context_composition"]["fallback"]["whole"] == 1
    assert q["arms"]["context"]["by_surface"]["new_nonempty"] == dict(n=2, whole=0)


def test_one_card_for_equal_visible_native_and_relay_responses():
    from hashlib import sha256

    raw = b"pictured source"
    h = sha256(raw).hexdigest()
    row = dict(
        id="example",
        source=h,
        references=[dict(text="Das Opfer.")],
        arms={
            m: dict(text="Brot." if m == "ink" else "Das Opfer.")
            for m in readers.METHODS
        },
    )
    cards, keys, images = readers.cards_for([row], {h: raw}, b"1" * 32)
    assert (
        len(cards) == 2
        and len(keys) == 2
        and sorted(len(k["arms"]) for k in keys.values()) == [1, 4]
    )
    assert all(
        set(c) == {"id", "source_png", "references", "answer", "answer_png"}
        and c["answer_png"] + ".png" in images
        for c in cards
    )


def test_physical_recount_retains_empty_slots_and_drawn_separators():
    from hashlib import sha256

    from scripts.etym import tla_translation_data as native
    from scripts.recount_tla_phrase_surfaces import from_png, from_slots

    tile = bytes([2]) * 1024
    key = sha256(tile).hexdigest()
    palette = {key: tile}
    for words in ((), ((key,),), ((), (key,), (), (), (key,), ())):
        assert from_png(native.pack(words, palette)) == from_slots(words)
    assert from_slots(((key,), (), (key,))) != from_slots(((key,), (key,)))
