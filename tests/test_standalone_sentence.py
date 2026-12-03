"""Check that changing an unseen pictured referent changes the actual copied ink."""

import numpy as np
import pytest

from ilm.visual_lm.natural_reason import read_runs
from ilm.visual_lm.standalone_page import answer_image, pack, unpack
from ilm.visual_lm.standalone_sentence import Page, VisualEditor, describe, difference


def simple(title):
    return Page((title,), (), (), ("refers", "moves"), ())


def test_induction_and_exchange_with_unseen_referent():
    writer = VisualEditor()
    for key in ("a", "b", "c", "d"):
        page = simple(key)
        writer.observe(page, [(key, "moves")])
    writer.freeze()
    training = [(simple(key), [(key, "moves")]) for key in ("e", "f", "g", "h")]
    writer.fit_ranker(training)
    page = simple("unseen")
    assert writer.write(page)[0] == ("unseen", "moves")
    assert writer.write(page.with_context(simple("other")))[0] == ("other", "moves")
    assert not writer.literal_ids()


def test_equal_edges_and_recovered_programs():
    page = simple("name")
    for answer in [
        ("name", "moves"),
        ("refers", "moves", "again"),
        ("moves",),
        ("refers",),
    ]:
        lo, hi, new = difference(page.sentence, answer)
        assert page.sentence[:lo] + new + page.sentence[hi:] == answer
        for rule in describe(page, new):
            assert rule.read(page) == new


def test_wrapping_and_unseen_bitmap_are_lossless():
    def ink(n):
        pix = np.zeros((32, 32), np.uint8)
        pix[n, 1:4] = n + 1
        return pix.tobytes()

    words = [ink(1), ink(2) + ink(3)]
    regions = dict(
        title=words[:1], section=[], before=words * 24, sentence=words, after=[]
    )
    page, palette = unpack(pack(regions))
    assert len(page.before) == 48 and len(page.section) == 0
    answer = answer_image((page.title[0], page.sentence[1]), palette, {})
    assert [w for line in read_runs(answer) for w in line] == words
    with pytest.raises(ValueError, match="dividers"):
        unpack(answer)


def test_wider_title_path_can_be_learned_from_distinct_given_names():
    from ilm.visual_lm.standalone_sentence import Span, Replacement

    pages = [
        Page((given, "family"), (), (), ("family", "left"), ())
        for given in ("one", "two")
    ]
    writers = [VisualEditor(), VisualEditor(full_title=True)]
    for writer in writers:
        for page in pages:
            writer.observe(page, [page.title + ("left",)])
        writer.freeze()
    key = ("replace", ("family",))
    full = Replacement((), Span("title", "trim", 0, 0), ())
    assert key not in writers[0].rules
    assert dict(writers[1].rules[key][1])[full] == 2
    assert writers[1].wider_title_items == 2


def test_select_span_requires_explicit_choice_for_a_repeated_sentence():
    from scripts.prepare_standalone_page import select_span

    paragraph = "Same. Same."
    with pytest.raises(ValueError, match="more than once"):
        select_span(paragraph, "Same.", None)
    assert select_span(paragraph, None, (6, 11)) == (6, 11)
    assert select_span("甲。乙。", "乙。", None) == (2, 4)
