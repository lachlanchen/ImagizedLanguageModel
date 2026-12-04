from io import StringIO

import pytest

from scripts.etym import tla_document_source as data


def word(*graphics):
    return {
        "eClass": "BTSWord",
        "graphics": [
            {"eClass": "BTSGraphic", "code": code, "innerSentenceOrder": order}
            for code, order in graphics
        ],
    }


def test_json_document_stream():
    objects = [{"escaped": 'quoted }," and [ characters'}, {}, {"large": "𓀀" * 100}]
    import json

    assert (
        list(data.documents(StringIO(json.dumps(objects, ensure_ascii=False)), 3))
        == objects
    )
    assert list(data.documents(StringIO("  [ ] \n"), 1)) == []
    for malformed in ('[{"x": 2},]', "[{}, {}", "[] x"):
        with pytest.raises(ValueError):
            list(data.documents(StringIO(malformed), 2))


def test_strict_path_and_native_boundaries():
    s = {"sentenceItems": [word(("A1", 1), ("-R4", 3)), word(("Aa1", 4))]}
    text, order, errors = data.path(s)
    assert not errors and order == [1, 3, 4]
    assert text == "𓀀𓊵 𓐍"
    bank = {}
    seq = data.native.encode(text, "source", bank)
    assert data.read(data.pack(seq, bank)) == seq
    assert data.sign("A1+A2") is None and data.sign("A0") is None
    assert data.sign("--R4") is None


def test_reject_marker_order_and_alternatives():
    for tag, error in (("BTSMarker", "marker"), ("BTSAmbivalence", "ambivalence")):
        assert (
            error in data.path({"sentenceItems": [word(("A1", 1)), {"eClass": tag}]})[2]
        )
    assert "missing_order" in data.path({"sentenceItems": [word(("A1", False))]})[2]
    assert (
        "repeated_or_decreasing_order"
        in data.path({"sentenceItems": [word(("A1", 4)), word(("B1", 4))]})[2]
    )
    ignored = word(("A1", 1))
    ignored["graphics"][0]["ignored"] = True
    assert "ignored_graphic" in data.path({"sentenceItems": [ignored]})[2]


def test_sources_and_translations_are_independent():
    a, b = " Buße. ", "Buße."
    assert data.text_key(a) == data.text_key(b)
    assert data.ink_key(data.native.encode(a, "target")) != data.ink_key(
        data.native.encode(b, "target")
    )
    s = {
        "sentenceItems": [word(("A1", 1))],
        "translation": {
            "translations": [
                {"value": "ransom", "lang": "en"},
                {"value": "", "lang": "de"},
            ]
        },
    }
    assert data.translation_fields(s) == [(0, {"value": "ransom", "lang": "en"})]


def test_all_parent_paths():
    nodes = {
        "t": ("BTSText", None, ["scene", "p"]),
        "scene": ("BTSTCObject", "Scene", ["c"]),
        "c": ("BTSTCObject", "TCObject", []),
    }
    assert data.lineage("t", nodes) == {
        "nearest_object_ids": ["scene"],
        "carrier_ids": ["c"],
        "unresolved_parent_ids": ["p"],
    }
