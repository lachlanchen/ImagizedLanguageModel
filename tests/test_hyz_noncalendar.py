from scripts.etym.qualify_hyz_noncalendar import excluded_shapes, retain, score
from scripts.etym.recount_hyz_noncalendar import parts


def test_editorial_aliases_and_date_positions_add_no_evidence():
    mask = excluded_shapes({1: [{"tokens": [("甲", "象"), ("象", "石")]}]})
    target = retain([("魚",), ("祭",), ("馬",), ("夕",), ("用",)], mask)
    base = retain([("魚",), ("祭",), ("馬",), ("用",)], mask)
    extra = retain(
        [("乙",), ("魚",), (), ("祭",), ("石",), ("馬",), ("卜",), ("用",), ("日",)],
        mask,
    )
    assert score(base, target) == score(extra, target)
    assert len(extra) == 4
    assert not retain([("魚", "象"), ("子",), ("辰",), ()], mask)
    assert score([], [])[0] == 0


def test_day_support_preserves_stem_specificity_and_calendar_modifiers():
    assert parts("by_jiazi") == ("jia", "zi")
    assert parts("jia") == ("jia",)
    assert parts("in_five_days") is None
