from dataclasses import replace

from scripts.etym import duan_historical_evidence as h
from scripts.etym.qualify_duan_kangxi import best, runs


def test_xml_columns_do_not_close_gaiji_gaps_or_include_annotations():
    raw = '<d/>甲 <note n="又、乙"/>乙&kxr-01723;丙。'
    s, loc = h.visible(raw)
    assert s == "甲乙\ufffc丙。"
    assert [raw[a:b] for a, b in loc] == ["甲", "乙", "&kxr-01723;", "丙", "。"]


def test_malformed_external_gaiji_are_unavailable():
    assert h.visible("甲kxr-12345;乙&kxr-54321甲")[0] == "甲\ufffc乙\ufffc甲"


def test_overlapping_seeds_ties_and_unpictured_winner():
    s = "甲乙丙丁戊己庚辛"
    u = h.Unit("f", 1, 0, len(s), s, s, True, False, True, None)
    v = replace(u, text=s[1:], keys=("x",) * (len(s) - 1))
    r = runs("又。" + s + "。" + s[1:])
    # Longest run may start in the lemma. It must extend beyond an echoed seed.
    a, b = best([u, v, v], r, s[:6])
    assert a == (-8, 0, 0, 2)
    assert b == (-7, 1, 0, 3)
    assert best([u, v], r, s) == [None, None]


def test_no_artificial_han_continuation_across_a_stop_or_sound_entry():
    s = "甲乙丙丁戊己"
    u = h.Unit("f", 1, 0, 6, s, s, True, False, True, ("x",) * 6)
    assert best([u], runs("甲乙丙。丁戊己。"), "") == [None, None]
    assert best([u], runs("甲乙丙丁戊己。"), "")[0] == (-6, 0, 0, 0)
    assert best([u], runs("甲乙丙丁戊己十五部。"), "") == [None, None]
    assert best([replace(u, explanatory=False)], runs(s), "") == [None, None]
