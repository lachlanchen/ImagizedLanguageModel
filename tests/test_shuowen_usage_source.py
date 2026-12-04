from collections import Counter

import pytest

from scripts.etym.qualify_shuowen_usage import quotations


def test_offsets_and_mask_are_in_original_explanation():
    raw = "山也。其形。詩曰：「東登丘，往觀。」"
    (row,) = quotations("丘", raw, Counter())
    assert row["work"] == "詩"
    assert raw[row["start"] : row["end"]] == row["quote"] == "東登丘，往觀。"
    assert raw[row["head_offset"]] == "丘"
    assert row["masked"] == "東登□往觀"


@pytest.mark.parametrize(
    "raw",
    [
        "山也。《詩》曰：東登丘。",
        "山也。《某篇》曰：“東登丘。”",
        "山也。《詩》曰：“東丘西丘。”",
        "山也。《詩》曰：“其丘也。”",
        "山也。《詩》曰：“山上有丘。”",
        "東西也。《詩》曰：“東丘西。”",
        "山也。《詩》曰：“此謂之丘。”",
        "山也。《詩》曰：“引《易》曰：「東登丘。」”",
    ],
)
def test_no_undeclared_rescue(raw):
    assert list(quotations("丘", raw, Counter())) == []
