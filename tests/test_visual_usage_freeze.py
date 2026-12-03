from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest
import torch
from PIL import Image

from ilm.visual_lm import usage_writer as core
from ilm.visual_lm.kaikki_lexical import Baseline
from scripts import freeze_visual_usage as freeze, write_visual_usage as cli


@pytest.fixture
def tiny(tmp_path):
    # Includes a real space, one unseen input raster and a candidate with an unseen output.
    blobs = [bytes([i] + [0] * 1023) for i in range(12)]
    keys = [core.key(b) for b in blobs]
    palette = dict(zip(keys, blobs, strict=True))
    rows = [
        dict(
            id=str(i),
            head=(keys[1],),
            example=(keys[1], keys[i + 2]),
            gloss=(keys[i + 5], keys[0], keys[i + 5]),
            translation=None,
        )
        for i in range(2)
    ]
    inv = core.Inventory.from_training(rows, palette)
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(134)
        model = core.Writer(
            inv, core.Config(width=12, heads=2, layers=1, ff=16, dropout=0)
        )
        with torch.no_grad():
            model.out.bias[0] = 15
        model.save(tmp_path, inv)
    net, inv = core.Writer.load(tmp_path, "cpu")
    lex, _ = Baseline.fit(rows)
    writer = cli.PageWriter(net, inv, lex)

    def row(i, head):
        return dict(
            id=f"page-{i}",
            head=(head,),
            examples=[
                dict(id=f"q-{j}", keys=seq)
                for j, seq in enumerate(((keys[1], keys[2]), (keys[1], keys[10])))
            ],
            candidates=[
                dict(id=f"a-{j}", keys=seq)
                for j, seq in enumerate(((keys[5],), (keys[6], keys[0], keys[11])))
            ],
        )

    return writer, [row(0, keys[1]), row(1, keys[9])], palette, tmp_path


def test_full_freeze_native_shapes_single_query_isolation(tiny, monkeypatch):
    writer, rows, pal, stage = tiny
    emitted = freeze.emit(stage, writer, rows, pal, 2, 2)
    assert len(emitted["cases"]) == 2
    from scripts.assess_visual_usage import read_pixels, verify_inputs

    archive = stage / "pixels.zip"
    pixels = read_pixels(archive)
    verify_inputs(emitted["cases"], rows, pixels)
    c = emitted["cases"][0]
    q = c["examples"][0]
    with ZipFile(archive) as z:

        def raw(h):
            data = z.read(h + ".png")
            assert sha256(data).hexdigest() == h
            return data

        assert set(pixels) == {s.removesuffix(".png") for s in z.namelist()}
        opts = [raw(v["png"]) for v in c["candidates"]]
        head = raw(c["head"])
        example = raw(q["png"])
        scores, fr, blind = writer.evaluate([(head, example, opts[::-1])])[0]
        for k in scores:
            assert scores[k] == pytest.approx(q["scores"][k][::-1], abs=2e-6, rel=2e-6)
        assert writer.generate(head, example) == fr
        assert writer.generate(head, example, True) == blind
        other = c["examples"][1]
        assert other["free"]["head_only"] == q["free"]["head_only"]
        assert q["free"]["conditioned"]["png"] == sha256(fr[0]).hexdigest()
        assert fr[1:] == ("eos", 0)
        assert Image.open(BytesIO(fr[0])).size == (1, 32)
        assert pixels[c["candidates"][1]["png"]][1] == core.key(bytes(1024))
        paths = [stage / k for k in ("h.png", "x.png", "first.png", "second.png")]
        for p, b in zip(paths, [head, example, *opts], strict=True):
            p.write_bytes(b)
        result = stage / "cli.png"
        trace = stage / "trace.json"
        base = [
            "usage",
            "--model",
            str(stage),
            "--head",
            str(paths[0]),
            "--example",
            str(paths[1]),
            "--output",
            str(result),
            "--trace",
            str(trace),
        ]
        monkeypatch.setattr(sys, "argv", base)
        cli.main()
        assert result.read_bytes() == fr[0]
        monkeypatch.setattr(
            sys,
            "argv",
            base + ["--candidate", str(paths[2]), "--candidate", str(paths[3])],
        )
        cli.main()
        assert result.read_bytes() == raw(q["choices"]["calibrated"]["png"])
        assert (
            json.loads(trace.read_bytes())["index"]
            == q["choices"]["calibrated"]["index"]
        )


def test_cap_distinct_from_empty_and_visible_space(tiny):
    writer, _, _, _ = tiny
    space = writer.inv.ids[core.key(bytes(1024))]
    assert cli.draw_free(writer.inv, ([space], "eos"))[2] == 1
    raw, stop, n = cli.draw_free(writer.inv, ([space] * 192, "cap"))
    assert (
        stop == "cap"
        and n == 192
        and cli.native(raw)[0] == (core.key(bytes(1024)),) * 192
    )
    with pytest.raises(ValueError):
        cli.draw_free(writer.inv, ([space], "cap"))


def test_structural_error_never_drops_one_head(tiny):
    writer, rows, pal, stage = tiny
    rows[1]["examples"][1]["keys"] = rows[1]["examples"][0]["keys"]
    with pytest.raises(ValueError, match="Source pair"):
        freeze.emit(stage, writer, rows, pal, 2, 2)


def test_existing_wrong_receipt_rejected_before_loading_any_source(
    tmp_path, monkeypatch
):
    model = tmp_path / "net"
    model.mkdir()
    lex = tmp_path / "lexical"
    lex.mkdir()
    p = tmp_path / "prep.json"
    p.write_text("{}")
    monkeypatch.setattr(freeze.data, "RECEIPT", p)
    with pytest.raises(ValueError, match="Changed release receipt"):
        freeze.authenticate(model, lex / "baseline.pkl", "wrong", "unused", "unused")


def test_relocated_fit_authenticates_all_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "ROOT", tmp_path)
    public = tmp_path / "references/evidence/kaikki_chinese_senses"
    public.mkdir(parents=True)
    receipt = public / "preparation.json"
    monkeypatch.setattr(freeze.data, "PUBLIC", public)
    monkeypatch.setattr(freeze.data, "RECEIPT", receipt)

    def payload(path):
        path.write_bytes(path.name.encode())
        return freeze.digest(path)

    files = {
        n: payload(public / n)
        for n in ("dev.sources.jsonl.gz", "characters.json", "tiles.bin.gz")
    }
    freeze.save(
        receipt,
        dict(enough_dev=True, counts={"dev": {"selected_heads": 2}}, files=files),
    )
    relative = receipt.relative_to(tmp_path)
    old_path = Path("/old/checkout") / relative
    prep_sha = freeze.digest(receipt)
    code = {}
    for module in (freeze, cli, freeze.data, freeze.kaikki_lexical, core):
        path = tmp_path / Path(module.__file__).name
        monkeypatch.setattr(module, "__file__", str(path))
        code[path.name] = payload(path)
    payload(tmp_path / "references/kaikki_example_sense_assessment_protocol.md")
    model = tmp_path / "writer"
    model.mkdir()
    members = {
        n: payload(model / n)
        for n in (
            "architecture.json",
            "output.json",
            "writer.safetensors",
            "ink.bin.gz",
            "training.jsonl.gz",
        )
    }
    freeze.save(
        model / "fit.json",
        dict(steps=2400, files=members, pins={str(old_path): prep_sha, **code}),
    )
    lexical = tmp_path / "baseline.pkl"
    freeze.save(
        tmp_path / "fit.json",
        dict(bindings={str(relative): prep_sha}, model_sha256=payload(lexical)),
    )
    hashes = (
        prep_sha,
        freeze.digest(model / "fit.json"),
        freeze.digest(tmp_path / "fit.json"),
    )
    pins, count = freeze.authenticate(model, lexical, *hashes)
    assert count == 2 and pins[str(relative)] == prep_sha and str(old_path) not in pins
    assert all(freeze.digest(tmp_path / k) == v for k, v in pins.items())
    (model / "ink.bin.gz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Changed production input"):
        freeze.authenticate(model, lexical, *hashes)
    with pytest.raises(ValueError, match="Conflicting fit bindings"):
        freeze.fit_paths({str(old_path): prep_sha, str(relative): "mismatch"})
