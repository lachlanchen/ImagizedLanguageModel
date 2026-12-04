"""Check the receipt validator using only hand-constructed pictured words."""

import pytest

from scripts import replay_masked_count_cli as replay


def candidate():
    text = "two words"
    trace = [
        dict(position=i, key=replay.words.key(w).hex(), probability=0.5)
        for i, w in enumerate(text.split())
    ]
    return dict(
        text=text,
        stop="length_complete",
        planned_length=2,
        length=2,
        length_probability=1.0,
        trace=trace,
    )


def test_reveal_order_and_readback():
    args = candidate()
    ink = replay.ink.answer(args["text"])
    replay.check_surface(args | {"png": replay.data.digest(ink)}, ink)
    reverse = args | {"trace": list(reversed(args["trace"]))}
    assert replay.check_trace("infill", reverse, {"": {2: 5}}, "absent") == {
        "width": 2,
        "nonleft_order": True,
    }
    with pytest.raises(ValueError):
        replay.check_trace("left", reverse, {"": {2: 5}}, "absent")
    with pytest.raises(ValueError):
        replay.check_trace(
            "infill", args | {"trace": args["trace"][:1] * 2}, {"": {2: 5}}, "absent"
        )


def test_shortest_width_on_tie_and_true_ar_cap():
    args = candidate() | {"length_probability": 0.5}
    with pytest.raises(ValueError):
        replay.check_trace("infill", args, {"": {1: 2, 2: 2}}, "absent")
    replay.check_ar({"length": 48, "stop": "cap"})
    with pytest.raises(ValueError):
        replay.check_ar({"length": 48, "stop": "eos"})
