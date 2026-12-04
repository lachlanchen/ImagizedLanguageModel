"""Exercise the full evidence path on a published FIT head and controlled writer returns."""

import json
from unittest.mock import Mock

import pytest

from ilm import derivative_ink as ink
from scripts import freeze_unlisted_head_writing as run
from scripts import queue_unlisted_head_writing as admission


@pytest.fixture
def example():
    evidence = run.cohort.PUBLIC.with_name("pictured_head_analysis")
    png = (evidence / "suffix_head.png").read_bytes()
    analysis = json.loads((evidence / "suffix_joint.json").read_bytes())
    source = dict(id="fit", group="fit-family", split="dev", ordinal=0, source=run.data.digest(png), png=png)
    images, trace = run.publish(png, analysis)
    page = images["page.png"]
    row = {k: source[k] for k in ("id", "group", "split", "ordinal")}
    row.update(analysis=analysis, head_png=source["source"], page_png=run.data.digest(page),
               attested_page_png=run.data.digest(page), base_sense=trace["base_sense"], page_status=trace["page_status"])
    reader = Mock()
    reader.predict.return_value = analysis
    masked = Mock()
    masked.predict.return_value = run.rendered("a visible reply", "no_eos")
    editor = Mock()
    editor.predict.return_value = run.rendered("another reply", "eos")
    return source, row, page, reader, masked, editor


def test_same_page_independent_runs(example):
    src, row, page, reader, masked, editor = example
    out = run.emit_case(src, row, page, page, reader, masked, editor)
    assert masked.predict.call_count == 2
    reader.predict.assert_called_once_with(src["png"], "joint")
    editor.predict.assert_called_once_with(page, "transfer")
    assert out["arms"]["masked"] == out["arms"]["attested"]
    assert out["arms"]["masked"]["stop"] == "no_eos"
    assert ink.read_answer(out["arms"]["base"]["png"]) == ink.read_source(page)["base_gloss"]
    assert out["seconds"]["head_to_masked"] >= out["seconds"]["masked_writer"]


def test_abstention_preserves_attested_control(example):
    src, row, page, reader, masked, editor = example
    analysis = row["analysis"] | dict(status="abstain", base=None, affix=None, rule=None, witness=None)
    reader.predict.return_value = analysis
    row.update(analysis=analysis, base_sense=None, page_png=None, page_status="analysis_abstained")
    out = run.emit_case(src, row, None, page, reader, masked, editor)
    for arm in ("masked", "edit", "base"):
        assert out["arms"][arm]["stop"] == "abstain" and ink.read_answer(out["arms"][arm]["png"]) == ""
    masked.predict.assert_called_once_with(page)
    editor.predict.assert_not_called()


def test_unmatched_pages_do_not_replace_recovered_page(example):
    src, row, page, reader, masked, editor = example
    supplied = ink.source("starkly", "star", "-ly", "a different indexed base")
    row.update(attested_page_png=run.data.digest(supplied))
    run.emit_case(src, row, page, supplied, reader, masked, editor)
    assert [c.args[0] for c in masked.predict.call_args_list] == [page, supplied]
    with pytest.raises(ValueError, match="Changed supplied"):
        run.emit_case(src, row, page, page, reader, masked, editor)
    with pytest.raises(ValueError, match="frozen evidence"):
        run.emit_case(src, row, supplied, supplied, reader, masked, editor)
    with pytest.raises(ValueError, match="Changed source"):
        run.emit_case(src | dict(ordinal=1), row, page, supplied, reader, masked, editor)


def test_joint_availability():
    source = run.data.read(run.AVAILABILITY, run.AVAILABLE_SHA)
    run.qualified(source)
    for row in source["cases"]:
        if row["split"] == "test" and row["ordinal"] >= 14:
            row["available"] = False
    source["counts"]["test"]["verified"] = sum(r["available"] for r in source["cases"] if r["split"] == "test")
    with pytest.raises(ValueError, match="Too few"):
        run.qualified(source)


def test_explicit_predecessor_exit(monkeypatch, tmp_path):
    monkeypatch.setattr(admission.serving, "WORK", tmp_path)
    monkeypatch.setattr(admission.serving, "PUBLIC", tmp_path)
    monkeypatch.setattr(admission.serving, "pins", lambda: dict(native_sha="n", qwen_sha="q"))
    (tmp_path / "result.json").write_text("{}")
    h = run.data.sha(tmp_path / "result.json")
    launch = dict(unit=admission.serving.UNIT, invocation="a"*32)
    (tmp_path / "launched.json").write_text(json.dumps(launch))
    exit_data = dict(unit=launch["unit"], INVOCATION_ID=launch["invocation"], result_sha256=h,
                     SERVICE_RESULT="success", EXIT_CODE="exited", EXIT_STATUS="0")
    for k, value in (("EXIT_STATUS", "1"), ("INVOCATION_ID", "b"*32), ("result_sha256", "0"*64)):
        (tmp_path / "exit.json").write_text(json.dumps(exit_data | {k: value}))
        with pytest.raises(ValueError, match="matching successful exit"):
            admission.prerequisites()
    (tmp_path / "exit.json").write_text(json.dumps(exit_data))
    assert admission.prerequisites()["serving_sha"] == h
