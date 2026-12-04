from unittest.mock import Mock

from ilm import derivative_ink as ink
from scripts import define_from_scan_count as product


def test_abstention_keeps_canonical_head_and_empty_answer(monkeypatch):
    analysis = {"head": "sample", "base": None, "affix": None, "status": "abstain"}
    reader = Mock()
    reader.predict.return_value = analysis
    writer = Mock()
    images, record = product.define(b"fixture input", reader, writer)
    assert images == {"head.png": ink.answer("sample"), "answer.png": ink.answer("")}
    assert record["stop"] == "abstain" and record["status"] == "analysis_abstained"
    assert record["base_sense"] is None and record["length"] == 0
    writer.predict.assert_not_called()


def test_blank_page_is_an_explicit_abstention(monkeypatch):
    page = ink.source("example", "exam", "-ple", "")

    def blank_page(reader, raw, mode):
        return {"page.png": page, "head.png": ink.answer("example")}, {
            "page_status": "ok",
            "analysis": {},
            "base_sense": None,
        }

    monkeypatch.setattr(product, "analyze", blank_page)
    writer = Mock()
    images, record = product.define(b"fixture", object(), writer)
    assert "page.png" not in images and record["page_status"] == "empty_page"
    assert record["stop"] == "abstain" and ink.read_answer(images["answer.png"]) == ""
    writer.predict.assert_not_called()
