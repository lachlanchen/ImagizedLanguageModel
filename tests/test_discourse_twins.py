"""Paired examples preserve whole-token scope and support all four readings."""

from scripts.etym.prepare_discourse_twins import occurrences, twins, Catalog
from ilm.visual_lm.discourse_actions import Edits


def surface(text):
    return tuple(map(ord, text))


def catalog(bank):
    model = object.__new__(Catalog)
    model.edits = Edits(
        {ord(".")},
        {ord("m"): ord("M"), ord("M"): ord("m")},
        ord("."),
        ord(","),
        ord('"'),
    )
    model.variants = model.edits.variants
    model.bank_exact = set(map(surface, bank))
    model.bank_eligible = {op for w in model.bank_exact for op in model.variants(w)}
    return model


def make(source, g1, g2, bank=(), prefer="hedge"):
    parts = [x.split() for x in (source, g1, g2)]
    src, *groups = [list(map(surface, t)) for t in parts]
    candidate, reason = twins(
        src, groups, parts, [occurrences(t) for t in parts], prefer, catalog(bank)
    )
    if candidate is not None:
        _, ts, tg, *_ = candidate
        for given in [src, ts]:
            for ans in [groups, tg]:
                assert catalog(bank).reachable(set(given), set(ans[0] + ans[1]))
    return candidate, reason


def test_two_word_hedge_with_group_and_case():
    example, _ = make(
        "alpha is said to jump beta",
        "alpha jump",
        "beta is Said to jump",
        ["is", "said", "Said", "to"],
    )
    assert example[0] == "hedge"
    assert example[2][1] == list(map(surface, ["beta", "is", "jump"]))
    a, group, b, name, source_pos, target_pos = example[4]
    assert (name, group, source_pos, target_pos) == ("said to", 1, 2, 2)
    assert a == list(map(surface, ["said", "to"])) and b == list(
        map(surface, ["Said", "to"])
    )


def test_erased_source_must_emit_original_target():
    candidate, _ = make("alpha possibly jumps omega", "alpha possibly jumps", "omega")
    assert candidate[0] == "exchange" and candidate[3] == [
        surface("alpha"),
        surface("omega"),
    ]
    assert candidate[2][0][1] == surface("possibly")
    assert make("a possibly b", "a possibly", "b")[0] is None


def test_first_clause_exclusive_word_and_duplicate_marker():
    candidate, _ = make(
        "both Alpha Alpha Omega both may may", "both Alpha may may", "both Omega"
    )
    assert candidate[0] == "exchange"
    assert candidate[3] == [surface("Alpha"), surface("Omega")]
    assert candidate[1].count(surface("Omega")) == 2
    assert occurrences(["said", "to,", "perhaps"]) == [
        ("said to", 0, 2, False),
        ("perhaps", 2, 3, True),
    ]


def test_edits_remain_single_and_keep_aliased_outcomes():
    cat = catalog([])
    base = surface("mars")
    assert cat.reachable({base}, {surface("Mars")}) == "edit"
    assert cat.reachable({base}, {surface("Mars.")}) is None
    assert len(cat.variants(base)) == 8 and cat.variants(base).count(base) == 3
