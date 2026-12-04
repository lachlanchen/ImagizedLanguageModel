import base64
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from ilm import derivative_ink as ink
from scripts import compare_derivative_qwen as comparator
from scripts import reserve_derivative_qwen as requests
from scripts.etym import affix_definition_data as data
from scripts.etym import prepare_affix_definitions as prep


def test_components_bridge_and_do_not_join_on_affix():
    groups = prep.families(
        [("beta", "alpha", "-t"), ("gamma", "beta", "g-"), ("delta", "elt", "-t")]
    )
    assert groups["gamma"] == groups["alpha"] != groups["delta"]
    assert prep.relation("tidiness", "tidy", "-ness", "suffix") == (
        "tidiness",
        "tidy",
        "-ness",
    )
    assert prep.relation("Tidiness", "tidy", "-ness", "suffix") is None


def test_gloss_boundary_and_cue_leaks():
    assert (
        prep.definition('first clause; more information; "used in a sentence"')
        == "first clause; more information"
    )
    assert prep.cue_leaks("redo", "do", "re-", "to REDO a task", ["perform again"])
    assert prep.cue_leaks("redo", "do", "re-", "perform a task", ["a task"])
    assert not prep.cue_leaks(
        "redo", "do", "re-", "complete some work", ["completed twice"]
    )


def test_request_and_display():
    src = ink.source("reader", "read", "-er", "interpret text")
    body = json.loads(requests.request(src))
    assert body["messages"] == [
        dict(role="system", content=requests.SYSTEM),
        dict(role="user", content="", images=[base64.b64encode(src).decode()]),
    ]
    assert comparator.display("a\nreader", None) == (
        ink.answer("a reader"),
        "native_ascii",
        8,
    )
    fallback = SimpleNamespace(previous=SimpleNamespace(render=lambda t: t.encode()))
    assert comparator.display("café", fallback) == (
        "café".encode(),
        "unicode_display",
        4,
    )


def test_other_split_damage_blocks_first_reference(tmp_path, monkeypatch):
    for key, folder in (
        ("PUBLIC", "data"),
        ("PRIVATE", "private"),
        ("NATIVE", "native"),
        ("QWEN", "qwen"),
    ):
        path = tmp_path / folder
        path.mkdir()
        monkeypatch.setattr(data, key, path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "RECEIPT", data.PUBLIC / "preparation.json")
    monkeypatch.setattr(data, "RESERVATION", tmp_path / "reservation.json")
    primary = {}
    refs = {}
    released = {}
    panels = {}
    qrows = []
    pictures = {}
    text = b"answer"
    for s in data.SPLITS:
        page = ink.source(s, "base", "-ed", "a base")
        h = data.digest(page)
        pictures[h + ".png"] = page
        r = dict(id=s, group=s, source=h)
        panels[s] = [dict(r, split=s)]
        fn = s + ".sources.jsonl.gz"
        prep.jsonl(data.PUBLIC / fn, [r])
        primary[fn] = data.sha(data.PUBLIC / fn)
        fn = s + ".references.jsonl.gz"
        prep.jsonl(data.PRIVATE / fn, [dict(id=s, definitions=["fixture"])])
        refs[fn] = data.sha(data.PRIVATE / fn)
        fn = s + ".emissions.jsonl.gz"
        prep.jsonl(data.NATIVE / fn, [dict(r, arms={"fixture": {"png": h}})])
        released[fn] = data.sha(data.NATIVE / fn)
        fn = s + ".pixels.zip"
        with ZipFile(data.NATIVE / fn, "w") as z:
            z.writestr(h + ".png", page)
        released[fn] = data.sha(data.NATIVE / fn)
        qrows.append(
            dict(
                r,
                split=s,
                png=h,
                text=text.decode(),
                utf8_member="text",
                http_member="http",
                http_sha256=data.digest(text),
            )
        )
    data.RECEIPT.write_text(json.dumps(dict(files=primary, private=refs)))
    monkeypatch.setattr(data, "PREPARATION_SHA256", data.sha(data.RECEIPT))
    data.RESERVATION.write_text(json.dumps(dict(cases=panels)))
    bindings = {
        str(p.relative_to(tmp_path)): data.sha(p)
        for p in (data.RECEIPT, data.RESERVATION)
    }
    native = data.NATIVE / "freeze.json"
    native.write_text(json.dumps(dict(files=released, bindings=bindings)))
    pins = [data.sha(native)]
    bindings[str(native.relative_to(tmp_path))] = pins[0]
    (data.QWEN / "responses.json").write_text(json.dumps(dict(cases=qrows)))
    (data.QWEN / "cost.json").write_text("{}")
    for fn, assets in [
        ("pixels.zip", pictures),
        ("raw.zip", {"http": text, "text": text}),
    ]:
        with ZipFile(data.QWEN / fn, "w") as z:
            for name, raw in assets.items():
                z.writestr(name, raw)
    freeze = data.QWEN / "freeze.json"
    freeze.write_text(
        json.dumps(
            dict(
                files={p.name: data.sha(p) for p in data.QWEN.iterdir()},
                bindings=bindings,
            )
        )
    )
    pins.append(data.sha(freeze))
    assert list(data.references("dev", *pins))[0]["definitions"] == ["fixture"]
    (data.NATIVE / "test.pixels.zip").write_bytes(b"changed")
    (data.PRIVATE / "dev.references.jsonl.gz").unlink()
    with pytest.raises(ValueError, match="Changed output test.pixels.zip"):
        next(data.references("dev", *pins))
