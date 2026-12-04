from types import SimpleNamespace

import pytest

from ilm.visual_lm.tla_routing import selective_route
from scripts.freeze_tla_translation import check_result
from scripts.etym import tla_translation_data as data


def test_route_counts_only_distinct_positions():
    route = selective_route(((), "a", "b", "x", "d"), ("a", "b", "y", "d", ()))
    assert route == dict(
        branch="learned", prefix=2, suffix=1, query_words=4, template_words=4
    )
    assert selective_route("ab", "ab")["suffix"] == 0
    assert selective_route("abc", "axc")["branch"] == "qwen"
    assert selective_route("abcdeuvw", "abcdefgw")["branch"] == "qwen"
    assert selective_route("a", "a")["branch"] == "qwen"
    assert selective_route("abcd", "acd")["branch"] == "learned"


def test_edit_must_reproduce_visible_native_surface():
    ink = [b"\xff" * 1024, b"\x7f" * 1024, b"\x33" * 1024]
    palette = {data.H(v): v for v in ink}
    a, b, c = [(k,) for k in palette]
    base, output = (a, b), (a, c)
    row = SimpleNamespace(id="t", target=base)
    training = {"t": row, "u": object(), "v": object()}
    result = dict(
        mode="edited",
        stop="end_of_template",
        training_id="t",
        base_png=data.pack(base, palette),
        png=data.pack(output, palette),
        length=3,
        verbatim_train=False,
        changed=True,
        trace=dict(
            target_old=[1, 2],
            target_new=[1, 2],
            replacement=[list(c)],
            witness_ids=[["u", "v"]],
        ),
    )
    assert check_result(result, "edited", training, {base}) is row
    with pytest.raises(ValueError):
        check_result(dict(result, length=2), "edited", training, {base})
    result["trace"]["replacement"] = [list(b)]
    with pytest.raises(ValueError):
        check_result(result, "edited", training, {base})


def test_selected_response_and_failed_call_accounting():
    from scripts.score_tla_routing import summary

    rows = []
    for branch, small, large, t in (
        ("learned", True, False, 1.5),
        ("qwen", True, False, None),
        ("learned", False, True, 2.0),
    ):
        chosen = small if branch == "learned" else large
        marks = dict(learned=small, qwen=large, route=chosen)
        rows.append(
            dict(
                branch=branch,
                teacher_active_s=t,
                student_seconds=0.1,
                chrf2=marks,
                whole=dict(primary=marks, secondary=marks),
            )
        )
    result = summary(rows)
    assert (
        result["sources"] == 3
        and result["saved_calls"] == 2
        and result["missing_teacher_durations"] == 1
    )
    assert result["avoided_teacher_active_s"] == 3.5
    assert result["whole"]["primary"]["paired_vs_qwen"] == dict(
        both=0, gains=1, losses=1, neither=1
    )
