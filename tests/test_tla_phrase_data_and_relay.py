import json
from zipfile import ZipFile

import pytest
from scripts.etym import tla_phrase_translation_data as d
from scripts.etym.prepare_tla_phrase_translation import select
from scripts import write_tla_cue_relay as relay
from scripts.freeze_tla_phrase_relay import writer


def test_component_exclusion_ranking_and_original_order():
    rows = [{"id": str(i), "component": c} for i, c in enumerate("xaabbcxd")]
    chosen = select("dev", rows, {"x"}, 3)
    assert [r["id"] for r in chosen] == ["1", "2", "3", "4", "5", "7"]
    ranked = sorted(
        (r for r in chosen if r["panel_rank"] is not None),
        key=lambda r: r["panel_rank"],
    )
    assert len({r["component"] for r in ranked}) == 3
    inv = select("dev", rows[::-1], {"x"}, 3)
    assert {r["id"]: r["panel_rank"] for r in inv} == {
        r["id"]: r["panel_rank"] for r in chosen
    }
    with pytest.raises(ValueError, match="few"):
        select("test", rows, {"a", "b"}, 4)


def test_two_complete_releases_and_source_order_required(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    receipt = tmp_path / "data.json"
    receipt.write_bytes(b"data")
    monkeypatch.setattr(d, "RECEIPT", receipt)
    img = d.native.pack((), {})
    h = d.native.H(img)
    src = dict(id="s", component="c", png_sha256=h)
    monkeypatch.setattr(d, "source_rows", lambda s, panel=False: [src])

    def make(folder, is_relay, wrong_id=False):
        folder.mkdir(exist_ok=True)
        seal = folder / "freeze.json"
        pins = {}
        bindings = {receipt.name: d.native.file_hash(receipt)}
        if is_relay:
            bindings["native/freeze.json"] = d.native.file_hash(
                tmp_path / "native/freeze.json"
            )
        for prefix in ("", "test_"):
            z = folder / (prefix + "pixels.zip")
            with ZipFile(z, "w") as a:
                a.writestr(h + ".png", img)
            cases = [
                dict(
                    id="wrong" if wrong_id else "s",
                    component="c",
                    arms={
                        k: dict(png=h)
                        for k in (
                            ("relay",)
                            if is_relay
                            else ("context", "ink", "nearest", "exchanged")
                        )
                    },
                    **{"source_png" if is_relay else "source": h},
                )
            ]
            p = folder / (prefix + "emissions.json")
            p.write_text(json.dumps(dict(cases=cases)))
            pins.update({f.name: d.native.file_hash(f) for f in (p, z)})
        seal.write_text(json.dumps(dict(files=pins, bindings=bindings)))
        return seal, d.native.file_hash(seal)

    n = make(tmp_path / "native", False)
    r = make(tmp_path / "relay", True)
    d.authenticate(*n, *r)
    with pytest.raises(ValueError, match="Wrong external"):
        d.authenticate(*n, r[0], "invented")
    wrong = make(tmp_path / "relay", True, True)
    with pytest.raises(ValueError, match="reordered"):
        d.authenticate(*n, *wrong)


def test_request_from_visible_unchanged_relay():
    key = d.native.H(bytes(range(256)) * 4)
    source = d.native.pack(((key,),), {key: bytes(range(256)) * 4})
    request = json.loads(
        relay.remove_attachment(writer.payload(source, [[1, ["lesen"]]]))
    )
    assert (
        request["messages"][0]["content"] == writer.SYSTEM
        and request["options"] == writer.OPTIONS
    )
    assert request["messages"][1] == {
        "role": "user",
        "content": writer.PREFIX + '[[1,["lesen"]]]',
    }
