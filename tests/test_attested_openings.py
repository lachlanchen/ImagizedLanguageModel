from scripts.fit_attested_openings import clauses, norm, bucket, witness
from ilm.visual_lm.attested_openings import OpeningFit, OpeningWriter


def cell(n):
    return bytes([n]) * 1024


def test_empirical_context_pooled_and_live_head(tmp_path):
    low, cap, headlow, headcap, was, it, first, second, new, end = map(
        cell, range(1, 11)
    )
    # Both first words have the same initial pair. The second word resolves
    # whether the attested prefix points to the head or uses a generic subject.
    h = [headlow + new]
    real = [headcap + new, was, low, first, end]
    fit = OpeningFit({end}, set())
    fit.observe(h, real, 2, [cap, first, end], 2)
    for tail in (second, second):
        fit.observe(h, [it, was, low, tail, end], 2, [cap, tail, end], 0)
    fit.save(tmp_path)
    writer = OpeningWriter(tmp_path)
    changed = [headlow + cell(99)]
    for arm, subject in (("context", headcap + cell(99)), ("pooled", it)):
        got, trace = writer.answer(
            changed, [cap, first, end, it, was, low, second, end, new], arm
        )
        assert got == [
            [subject, was, low, first, end],
            [it, was, low, second, end],
            [new],
        ]
        assert trace["clauses"][0]["changed"] and not trace["clauses"][1]["changed"]
    assert writer.answer(h, [], "context")[0] == []


def test_identity_competes_at_same_context_and_abbreviations_split(tmp_path):
    head, cue, tail, stop, closer = map(cell, range(11, 16))
    fit = OpeningFit({stop}, {closer})
    full = [head, cue, tail + stop]
    fit.observe([head], full, 1, full[1:], 1)
    # The second training case makes the ambiguous first word an intact head.
    fit.observe([cue], [cue, head, stop], 1, [head, stop], 1)
    fit.save(tmp_path)
    writer = OpeningWriter(tmp_path)
    assert writer.answer([head], full[1:], "pooled")[0] == [full[1:]]
    assert writer.answer([head], full[1:], "context")[0] == [full]
    assert writer.group([cue + stop, tail + stop + closer, head]) == [
        [cue + stop],
        [tail + stop + closer],
        [head],
    ]


def test_mining_preserves_qualification_referent_and_verb():
    def w(head, text):
        return witness(head, next(clauses(text)))

    ex = w("voss", "Voss was probably named for a river.")
    assert (ex.cut, ex.pointer, ex.cue) == (2, 2, "participle")
    assert w("old name", "Old name is derived from another term.").cut == 3
    assert w("x", "The expression ultimately came from French.") is None
    assert w("x", "Its name came from a farm.").cut == 3
    assert w("x", "It might have been borrowed from French.") is None
    assert w("x", "The term was not named for its first owner.") is None
    assert w("x", "It was donated to the library.") is None
    assert list(clauses("It comes from French")) == []
    assert norm("Ｓeven   HILLS") == "seven hills"
    assert bucket("Ｓeven   HILLS") == bucket("seven hills")
