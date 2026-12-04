"""Regression checks for physical input, target replay and family-excluded retrieval."""

from pathlib import Path
import gzip
import json
import subprocess
import sys

from ilm import derivative_ink as codec
from ilm import derivational_definition_baseline as writer


def row(id_, group, head, base, affix, gloss, target):
    src = dict(id=id_, group=group, head=head, base=base, affix=affix, base_gloss=gloss)
    return dict(**src, targets=[target], programs=[writer.induce(src, target)])


def test_inflections_and_order():
    src = dict(head="carrier", base="carry", base_gloss="to move an object")
    q = dict(head="flier", base="fly", base_gloss="to travel over water")
    p = writer.induce(src, "A carrier carries; it can carry.")
    assert writer.render(src, p) == "A carrier carries; it can carry."
    assert writer.render(q, p) == "A flier flies; it can fly."
    assert writer.render(dict(q, base="play"), p) is None
    for base, surface, other, changed in (
        ("bake", "baking", "rake", "raking"),
        ("stop", "stopping", "hop", "hopping"),
    ):
        p = writer.induce(dict(src, base=base), surface)
        assert writer.render(dict(q, base=other), p) == changed


def test_gloss_program_replays_native_text():
    src = dict(head="aabb", base="aaaa", base_gloss="To pitch, carry a sack.")
    other = dict(head="ccdd", base="cccc", base_gloss="To grind, carry two baskets.")
    p = writer.induce(src, "An instrument to pitch, carry a sack.")
    assert writer.render(other, p) == "An instrument to grind, carry two baskets."
    p = writer.induce(src, "Able to carry a sack...")
    assert writer.render(other, p) == "Able to carry two baskets..."
    p = writer.induce(src, "Letters: xaaaay.")
    assert writer.render(other, p) == "Letters: xaaaay."


def test_family_filter_and_affix_priority():
    rows = [
        row("a", "same", "rewind", "wind", "re-", "turn a crank", "Turn again."),
        row("b", "other", "rerun", "run", "re-", "move", "Repeat a run."),
        row("c", "third", "winder", "wind", "-er", "turn a crank", "A hand tool."),
    ]
    rt = writer.Baseline(rows)
    ranked, _ = rt.rank(rows[0], exclude="same")
    assert ranked == [1]
    ranked, _ = rt.rank(dict(rows[0], affix="???"), exclude="same")
    assert ranked[0] == 2
    rt.select()
    assert all(k in writer.POLICIES for k in rt.selection["affixes"].values())


def test_png_entry_and_cli(tmp_path):
    rows = [row("w", "f", "rewalk", "walk", "re-", "travel by foot", "To walk again.")]
    selected = {"global": "donor_program", "affixes": {}}
    model = tmp_path / "model"
    model.mkdir()
    raw = gzip.compress(json.dumps(dict(rows=rows, selection=selected)).encode())
    (model / "model.json.gz").write_bytes(raw)
    (model / "fit.json").write_text(
        json.dumps(dict(files={"model.json.gz": writer.sha(raw)}))
    )
    src = codec.source("repaint", "paint", "re-", "apply color")
    rt = writer.Baseline.load(model)
    result = rt.predict_all(src)
    for mode, record in result.items():
        assert record == rt.predict(src, mode)
        assert record["stop"] == "eos"
        assert record["length"] == len(codec.read_answer(record["png"]))
    assert codec.read_answer(result["transfer"]["png"]) == "To paint again."
    assert codec.read_answer(result["nearest"]["png"]) == "To walk again."
    (tmp_path / "source.png").write_bytes(src)
    args = [
        sys.executable,
        "-m",
        "scripts.write_derivational_definition",
        str(tmp_path / "source.png"),
        "--model",
        str(model),
        "--mode",
        "transfer",
        "--output",
        str(tmp_path / "answer.png"),
        "--trace",
        str(tmp_path / "trace.json"),
    ]
    subprocess.run(args, cwd=Path(__file__).resolve().parents[1], check=True)
    assert (tmp_path / "answer.png").read_bytes() == result["transfer"]["png"]
    assert json.loads((tmp_path / "trace.json").read_bytes()) == {
        k: value for k, value in result["transfer"].items() if k != "png"
    }


def test_multiple_senses_vote_and_provenance():
    a = row("01", "f1", "reader", "read", "-er", "inspect text", "A device.")
    a["targets"].append("Someone who reads.")
    a["programs"].append(writer.induce(a, a["targets"][1]))
    b = row("02", "f2", "writer", "write", "-er", "create text", "Someone who writes.")
    rt = writer.Baseline([a, b], {"global": "donor_program", "affixes": {}})
    src = codec.source("feeder", "feed", "-er", "inspect text")
    result = rt.predict_all(src)
    assert codec.read_answer(result["nearest"]["png"]) == "A device."
    assert codec.read_answer(result["transfer"]["png"]) == "Someone who feeds."
    assert result["transfer"]["trace"]["training_sense_index"] == 1
