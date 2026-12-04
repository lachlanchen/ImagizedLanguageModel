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
