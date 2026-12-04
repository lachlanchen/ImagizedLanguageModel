from unittest.mock import Mock

import pytest

from scripts import define_from_head as product


def test_only_predicted_base_can_be_read(monkeypatch):
    lookup = Mock(return_value=("attached base sense", {"rank": 1}))
    monkeypatch.setattr(product, "read_base_sense", lookup)
    data = dict(head="starkly", base="stark", affix="-ly", status="ok")
    png = product.ink.answer(data["head"])
    files, result = product.publish(png, data)
    assert result["writer_status"] == "not_requested"
    assert (
        product.ink.read_source(files["page.png"])["base_gloss"]
        == "attached base sense"
    )
    same = dict(data, base="starkly")
    with pytest.raises(ValueError, match="distinct base"):
        product.publish(png, same)
    assert (
        product.publish(png, dict(data, status="abstain"), "masked")[1]["writer_status"]
        == "no_page"
    )
    lookup.assert_called_once_with("stark")


def test_requested_writer_requires_assets_and_page(monkeypatch, tmp_path):
    lookup = Mock(return_value=None)
    monkeypatch.setattr(product, "read_base_sense", lookup)
    monkeypatch.setattr(product, "MODELS", tmp_path)
    generate = Mock()
    monkeypatch.setattr(product, "generate", generate)
    data = dict(head="starkly", base="stark", affix="-ly", status="ok")
    png = product.ink.answer(data["head"])
    files, result = product.publish(png, data, "edit")
    assert result["page_status"] == "base_sense_unavailable"
    assert list(files) == ["head.png"]
    lookup.return_value = ("a base definition", {"rank": 1})
    files, result = product.publish(png, data, "edit")
    assert result["writer_status"] == "weights_unavailable" and "page.png" in files
    generate.assert_not_called()
    path, assets = product.writer_assets("edit")
    path.mkdir()
    for name in assets:
        (path / name).touch()
    generate.return_value = (
        {"png": product.ink.answer("written definition"), "stop": "eos"},
        "character_cells",
    )
    files, result = product.publish(png, data, "edit")
    generate.assert_called_once_with(files["page.png"], "edit", path)
    assert (
        result["writer_status"] == "written"
        and result["definition"]["text"] == "written definition"
    )
    assert set(files) == {"head.png", "page.png", "answer.png"}


def test_first_sense_is_exact_pos_and_original_parser(tmp_path, monkeypatch):
    from hashlib import sha256
    from zipfile import ZipFile
    from ilm import derivative_base_sense as sense

    path = tmp_path / "wordnet.zip"
    with ZipFile(path, "w") as z:
        for pos in sense.PARTS:
            rows = []
            data = bytearray()
            for key, glosses in [
                ("reform", ["other word"]),
                ("form", ['word; "example"', "alternative"]),
                ("unknown", ["é", "usable later sense"]),
            ]:
                offsets = []
                for gloss in glosses:
                    off = f"{len(data):08d}"
                    offsets.append(off)
                    data.extend(f"{off} | {pos} {gloss}\n".encode())
                rows.append(f"{key} n {len(offsets)} 0 0 0 " + " ".join(offsets))
            z.writestr("wordnet/index." + pos, "\n".join(rows))
            z.writestr("wordnet/data." + pos, data)
    monkeypatch.setattr(sense, "WN", path)
    monkeypatch.setattr(sense, "PINS", {path: sha256(path.read_bytes()).hexdigest()})
    caches = (sense._archive, sense._index, sense._lookup)
    for fn in caches:
        fn.cache_clear()
    try:
        gloss, address = sense.read_base_sense("form")
        assert (gloss, address["pos"], address["rank"]) == ("noun word", "noun", 1)
        assert sense.read_base_sense("unknown") is None
        assert sense.read_base_sense("ref") is None
        assert sense.read_base_sense("n/a") is None
    finally:
        for fn in caches:
            fn.cache_clear()
