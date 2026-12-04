import pytest

from scripts.etym import tla_dictionary_spelling as data


def word(*pairs):
    return {
        "eClass": "x//BTSWord",
        "graphics": [
            {"eClass": "x//BTSGraphic", "code": c}
            | ({"innerSentenceOrder": n} if n is not None else {})
            for c, n in pairs
        ],
    }


def test_editorial_list_and_explicit_order():
    assert data.word_graph(word(("G1", None))) == ("renderable", "singleton", "𓄿")
    assert data.word_graph(word(("G1", None), ("-A1", None))) == (
        "renderable",
        "stored_list",
        "𓄿𓀀",
    )
    assert data.word_graph(word(("G1", 2), ("A1", 5))) == (
        "renderable",
        "explicit_increasing",
        "𓄿𓀀",
    )


@pytest.mark.parametrize(
    "pairs", [(("G1", 3), ("A1", 2)), (("G1", 1), ("A1", None)), (("G1", True),)]
)
def test_reject_uncertain_order(pairs):
    assert data.word_graph(word(*pairs))[0] == "uncertain_order"


def test_layout_and_ignored_sign_are_not_simplified():
    assert data.word_graph(word(("A1:G1", None)))[0] == "unsupported_code"
    w = word(("G1", None))
    w["graphics"][0]["ignored"] = True
    assert data.word_graph(w)[0] == "ignored_graphic"
