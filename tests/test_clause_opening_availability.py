from itertools import product

from scripts import audit_clause_opening_availability as audit


def tokens(text):
    return tuple((w.encode(), w.casefold()) for w in text.split())


(DOT,) = tokens(".")


def test_later_resume_can_admit_a_noncanonical_literal():
    s = tokens("A and red blue green gold .")
    a = tokens("A .")
    b = tokens("It red blue green gold .")
    bank = {(), (b"It", b"red")}
    counts = audit.diagnose(s, a, b, DOT, bank)
    assert counts == audit.brute(s, a, b, DOT, bank)
    assert (
        counts["strong_union"]
        and counts["strong_bank"]
        and not counts["canonical_strong_bank"]
    )
    assert not counts["source_copy"]


def test_learning_disallows_overlap_and_caps_width():
    s = tokens("a b c d e f")
    a = tokens("a b c .")
    b = tokens("X c d e f")
    assert (
        audit.opening(s, a, b, DOT) == audit.raw_opening(s, a, b, DOT) == (b"X", b"c")
    )
    assert audit.opening(s, tokens("a b c d ."), b, DOT) is None
    assert audit.opening(s, a, tokens("X Y Z Q d e f"), DOT) is None


def test_independent_casing_relaxations():
    s = tokens("A sang and went home .")
    a = tokens("a sang .")
    b = tokens("a went home .")
    f = audit.diagnose(s, a, b, DOT, {()})
    assert f == audit.brute(s, a, b, DOT, {()})
    assert f["both_fold_copy"] and not any(
        f[k] for k in ("first_fold_copy", "second_fold_copy", "source_copy")
    )


def test_short_repeated_words_exhaustive_recount():
    bank = {(), (b"B",), (b"a", b"a")}
    for raw in product(("a", "B"), repeat=4):
        s = tokens(" ".join(raw))
        for cut in (1, 2, 3):
            a = s[:cut] + (DOT,)
            for length in range(1, 5):
                for words in product(("a", "B", "b"), repeat=length):
                    b = tokens(" ".join(words))
                    assert audit.brute(s, a, b, DOT, bank) == audit.diagnose(
                        s, a, b, DOT, bank
                    )
                    assert audit.raw_opening(s, a, b, DOT) == audit.opening(
                        s, a, b, DOT
                    )


def test_frequency_ties_and_empty_reservation(monkeypatch):
    monkeypatch.setattr(audit, "BANK", 2)
    monkeypatch.setattr(audit, "HALF", 4)

    def rows():
        for i, literal in enumerate(("She", "It", "It", "She")):
            s = tokens("A moved and went home .")
            b = tokens(literal + " went home .")
            yield str(i), s, tokens("A moved ."), b, [literal, "went", "home", "."]

    bank = audit.learn(rows(), DOT, audit.opening)
    assert bank == audit.learn(rows(), DOT, audit.raw_opening)
    empty, she = bank["entries"]
    assert empty["pages"] == 0 and empty["first_id"] is None
    assert (
        she["first_spelling"] == ["She"]
        and she["pages"] == 2
        and she["first_id"] == "0"
    )
