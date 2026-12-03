from dataclasses import replace
import pytest

from scripts.etym.audit_coordination_auxiliary_voice import Token, evidence, index_edges


def sentence(
    child="nsubj", aux_link=None, xpos="VBD", feats="VerbForm=Fin", progressive=False
):
    parentrel, auxrel = ("nsubj", "aux") if progressive else ("nsubj:pass", "aux:pass")

    def token(i, form, lemma, pos, tag, features, h, rel, deps):
        return Token(str(i), form, lemma, pos, tag, features, str(h), rel, deps, "_")

    return [
        token(1, "The", "the", "DET", "DT", "_", 2, "det", "2:det"),
        token(
            2,
            "band",
            "band",
            "NOUN",
            "NN",
            "_",
            4,
            parentrel,
            "4:" + parentrel + "|6:" + child,
        ),
        token(
            3,
            "was",
            "be",
            "AUX",
            "VBD",
            "VerbForm=Fin",
            4,
            auxrel,
            "4:" + auxrel + ("|6:" + aux_link if aux_link else ""),
        ),
        token(
            4,
            "playing" if progressive else "hired",
            "play" if progressive else "hire",
            "VERB",
            "VBG" if progressive else "VBN",
            "VerbForm=Part",
            0,
            "root",
            "0:root",
        ),
        token(5, "and", "and", "CCONJ", "CC", "_", 6, "cc", "6:cc"),
        token(6, "left", "leave", "VERB", xpos, feats, 4, "conj", "4:conj:and"),
    ]


def result(rows):
    b, e = index_edges(rows)
    return evidence({t.id: t for t in rows if t.id.isdigit()}, b, e, "4", "6")


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, "omit"),
        (
            dict(
                child="nsubj:pass",
                xpos="VBN",
                feats="VerbForm=Part",
                aux_link="aux:pass",
            ),
            "retain_passive",
        ),
        (
            dict(child="nsubj:pass", xpos="VBN", feats="VerbForm=Part"),
            "compatible_passive",
        ),
        (
            dict(xpos="VBG", feats="VerbForm=Part", aux_link="aux", progressive=True),
            "retain_progressive",
        ),
        (dict(xpos="VBN", feats="VerbForm=Part"), "unknown"),
        (dict(aux_link="aux:pass"), "unknown"),
        (dict(feats="VerbForm=Fin|Voice=Pass"), "unknown"),
    ],
)
def test_voice_and_auxiliary_evidence(options, expected):
    row = result(sentence(**options))
    assert row["action"] == expected and row["span"] == [1, 2]


def test_missing_or_ambiguous_subject_never_supplies_an_active_label():
    rows = sentence()
    assert (
        result([*rows, replace(rows[1], id="5.1", head="_", rel="_", deps="6:nsubj")])[
            "action"
        ]
        == "unknown"
    )
    rows[1] = replace(rows[1], deps="4:nsubj:pass")
    assert result(rows)["reason"] == "no_enhanced_second_subject"


def test_raw_recount_recognizes_active_finite_and_a_separate_modal():
    from scripts.etym.recount_coordination_auxiliary_voice import independent

    rows = sentence()

    def classify(ts):
        return independent([list(vars(t).values()) for t in ts], "4", "6")[0]

    assert classify(rows) == "omit"
    modal = Token(
        "7", "should", "should", "AUX", "MD", "VerbForm=Fin", "6", "aux", "6:aux", "_"
    )
    assert classify(rows + [modal]) == "unknown"
