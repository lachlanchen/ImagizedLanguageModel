from itertools import product

from scripts.recount_tla_dictionary_ceiling import (
    ceiling,
    classify,
    dynamic,
    length_buckets,
)


def test_unrestricted_distances_include_farther_forms_and_ties():
    forms = [(), (1,), (2,), (1, 2), (2, 1), (2, 2, 2, 2)]
    assert list(dynamic((1, 2), length_buckets(forms), len(forms))) == [
        2,
        1,
        1,
        0,
        2,
        3,
    ]
    assert list(dynamic((), length_buckets(forms), len(forms))) == list(map(len, forms))
    assert classify(1, 0, None, 2) == "absent"
    assert classify(1, 1, 2, 1) == "farther_gold"
    assert classify(1, 1, 1, 2) == "equal_to_fit"
    assert classify(1, 2, 2, 1) == "worse_than_fit"
    assert classify(1, 0, 0, 2) == "ambiguous_closer"
    assert classify(2, 1, 1, 1) == "unique_recovered"


def test_mandatory_and_optional_upper_bounds_by_enumeration():
    rows = [
        dict(gold="a", baseline="x", nearest_dict_ids=["a", "b"]),
        dict(gold="c", baseline="c", nearest_dict_ids=["e"]),
        dict(gold="f", baseline="f", nearest_dict_ids=["f", "g"]),
    ]
    summary = ceiling(rows, lambda _: True)
    for fallback, name in [
        (False, "must_select_ceiling"),
        (True, "optional_fallback_ceiling"),
    ]:
        choices = [
            r["nearest_dict_ids"] + ([r["baseline"]] if fallback else []) for r in rows
        ]
        assert summary[name] == max(
            sum(a == r["gold"] for a, r in zip(seq, rows)) for seq in product(*choices)
        )
    assert summary["forced_losses"] == 1
    assert summary["baseline_hits_exposed_to_any_wrong_id"] == 2
