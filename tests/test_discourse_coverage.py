from scripts.etym.audit_discourse_coverage import (
    Store,
    anchored,
    coref,
    marker_counts,
    replay,
    skip,
)
import pytest


def route(source, target, bank=()):
    def atoms(s):
        return tuple(map(ord, s))

    marks = {ord(c) for c in ".,"}
    page = Store([atoms(s) for s in source], marks)
    stored = Store([atoms(s) for s in bank], marks)
    stores = {"p": page, "b": stored}
    available = {
        g: (t, i, j) for t, s in stores.items() for g, (i, j) in s.glyph.items()
    }
    endings = [(s, atoms(s)) for s in ("s", "es", "ed", "ing", "ly")]
    swap = {c: ord(c.swapcase()) for c in "Rr"}
    a = anchored(atoms(target), target, page, "p", available, endings, swap, marks)
    if a:
        assert replay(a, stores) == atoms(target)
    return a


def test_edits_require_exact_stem_and_native_introduced_glyphs():
    assert route(["root"], "roots") is None
    assert route(["root"], "roots", ["else"])[2] == "add_s"
    assert route(["rooted"], "root")[2] == "drop_ed"
    assert route(["root", "R"], "Root")[2] == "case"
    assert route(["root", "."], ".root")[2] == "add_left"
    assert route([",root"], "root")[2] == "drop_left"
    assert route(["root", ","], "root,")[2] == "add_right"
    assert route(["root.", "r"], "Root", ["R"]) is None
    assert route(["root", "code"], "rooting") is None
    assert route(["."], ".s", ["as"]) is None
    assert route(["r", "R"], "R")[2] == "case"


def test_selection_and_sentence_local_marker_accounting():
    r = dict(
        discourse_type="SINGLE_RELATIVE",
        coherent_second_sentence="",
        incoherent_first_sentence="a",
        incoherent_second_sentence="b",
    )
    assert skip(r) is None
    assert skip(dict(r, coherent_second_sentence="x")) == "second_source_nonempty"
    assert skip(dict(r, discourse_type="PAIR_CONN")) == "not_single"
    before, after = marker_counts(
        "May may MAYBE said to perhaps.", ["It may be said", "to do so."]
    )
    assert before["may"] == 2 and after["may"] == 1
    assert before["said to"] == 1 and after["said to"] == 0
    assert before["perhaps"] == 1 and after["perhaps"] == 0
    assert coref("1.0") == 1 and coref("0") == 0
    with pytest.raises(ValueError):
        coref("unknown")
