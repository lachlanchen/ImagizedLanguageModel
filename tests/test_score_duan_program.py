from scripts.score_duan_program import parse, grade_facet, complete, paired
from scripts.duan_program_panel import select


def test_two_fields_remain_distinct():
    def facets(text):
        return parse(
            tuple(text), "切", "部", set("一十二"), set("甲乙丙丁一二十三切部")
        )

    spells, groups = facets("甲乙切。甲乙切。十二部。")
    assert spells == {("甲", "乙")} and groups == {("十", "二")}
    assert grade_facet(spells, facets("甲丙切。")[0], True) == "upper_only"
    assert grade_facet(spells, facets("丁乙切。")[0], True) == "lower_only"
    assert (
        grade_facet(spells, facets("甲丙切。甲乙切。")[0], True)
        == "multiple_predictions"
    )
    assert grade_facet(groups, facets("二部。")[1]) == "wrong"
    assert facets("乙。切。部。") == (set(), set())
    assert grade_facet(set(), set()) == "no_target"


def test_ended_exact_and_headword_pairs():
    seq = ("x",)
    assert complete(seq, "program_end", [seq])
    assert not complete(seq, "cap", [seq]) and not complete(seq, "eos", [])
    rows = [
        dict(headword=h, arms={"learned": {"exact": a}, "prior": {"exact": b}})
        for h, a, b in [("A", True, False), ("A", False, False), ("B", False, True)]
    ]
    p = paired(rows, "exact", "prior")
    assert p["gains"] == p["losses"] == 1 and p["headword_difference"] == -0.25


def test_reservation_uses_unique_headwords_and_only_source_identity():
    rows = [dict(id=f"case/{i}", headword=str(i // 2)) for i in range(60)]
    selected = select(rows)
    assert len(selected) == 24 and selected == select(rows[::-1])
    assert len({int(k.split("/")[-1]) // 2 for k in selected}) == 24
