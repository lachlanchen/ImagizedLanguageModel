import pytest

from scripts.score_open_count_canvas import split_summary


def sense(cells, loss):
    return dict(
        cells_with_stop=cells,
        words=1,
        closed_zero_word_positions=[],
        bits=dict(infill=loss, left=loss, autoregressive=cells),
    )


def test_multisense_family_bootstrap_keeps_one_vote_per_family():
    rows = [
        dict(group="b", senses=[sense(8, 16)]),
        dict(group="c", senses=[]),
        dict(group="a", senses=[sense(9, 3), sense(3, 0)]),
    ]
    report = split_summary(rows)
    assert report == split_summary(list(reversed(rows)))
    assert (
        report["enrolled"],
        report["reference_families"],
        report["senses"],
        report["cells_with_stop"],
    ) == (3, 2, 3, 20)
    assert report["arms"]["infill"]["bits_per_cell"] == pytest.approx(19 / 20)
    for m in ("infill", "left"):
        paired = report["open_minus_autoregressive"][m]
        assert paired["mean_family_bpc_difference"] == pytest.approx((1 - 0.75) / 2)
        assert paired["ci95"] == [-0.75, 1.0]
