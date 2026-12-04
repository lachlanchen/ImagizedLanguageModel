from io import BytesIO
import json
from zipfile import ZipFile

import pytest
from PIL import Image

from scripts.etym import shuowen_usage_data as data
from scripts.etym.qualify_shuowen_usage import save_rows


def test_native_mask_and_unknown_ink():
    # Preserve the physical identity of an unfamiliar shape, even when it is absent from FIT.
    image = Image.new("L", (64, 32), 127)
    image.paste(191, (32, 0, 64, 32))
    buf = BytesIO()
    image.save(buf, format="PNG")
    assert data.read_context(buf.getvalue()) == (
        data.MASK_KEY,
        data.codh.digest(bytes([64]) * 1024),
    )
    for n in (0, 2):
        page = Image.new("L", (64, 32), 127 if n == 2 else 0)
        buf = BytesIO()
        page.save(buf, format="PNG")
        with pytest.raises(ValueError, match="one physical mask"):
            data.read_context(buf.getvalue())


def test_joint_guard_checks_other_split_before_dev_labels(tmp_path, monkeypatch):
    public = tmp_path / "references/evidence/shuowen_usage_data"
    native = public.with_name("shuowen_context_reading")
    private = tmp_path / "never_created"
    public.mkdir(parents=True)
    native.mkdir()
    monkeypatch.setattr(data.codh, "ROOT", tmp_path)
    monkeypatch.setattr(data.old, "ROOT", tmp_path)
    monkeypatch.setattr(data, "PUBLIC", public)
    monkeypatch.setattr(data, "PRIVATE", private)
    monkeypatch.setattr(data, "RECEIPT", public / "preparation.json")
    files = {}
    bindings = {}
    for p in [
        data.RECEIPT,
        tmp_path / "models/shuowen_context_reader/fit.json",
        public.with_name("shuowen_context_assessment") / "reservation.json",
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")
        bindings[str(p.relative_to(tmp_path))] = data.codh.file_hash(p)
    sources = {}
    monkeypatch.setattr(data, "_rows", lambda s: sources[s])
    for s in ("dev", "test"):
        digest = data.codh.digest(s.encode())
        src = dict(id=s, group=s, split=s, source=digest, context=digest)
        sources[s] = [src]
        arms = {
            k: dict(gloss="", state={}, stop="complete", png=digest)
            for k in ("ordered", "bag", "image", "exchanged", "context")
        }
        if s == "test":
            del arms["image"]
        path = native / (s + ".emissions.jsonl.gz")
        save_rows(path, [src | dict(arms=arms, donor_id=None)])
        files[path.name] = data.codh.file_hash(path)
        path = native / (s + ".pixels.zip")
        with ZipFile(path, "w") as z:
            for ext in ("jpg", "png"):
                z.writestr(digest + "." + ext, s.encode())
        files[path.name] = data.codh.file_hash(path)
    (native / "cost.json").write_bytes(b"{}")
    files["cost.json"] = data.codh.file_hash(native / "cost.json")
    seal = native / "freeze.json"
    seal.write_text(json.dumps(dict(bindings=bindings, files=files)))
    with pytest.raises(ValueError, match="Missing comparison"):
        data.references("dev", data.codh.file_hash(seal))
    (native / "test.pixels.zip").write_bytes(b"x")
    with pytest.raises(ValueError, match="Broken binding"):
        data.references("dev", data.codh.file_hash(seal))


def test_reference_only_shape_and_unavailable_cell():
    from scripts.etym.shuowen_usage_reference_ink import attach_ink

    rows = [{"gloss": "Ａ也"}, {"gloss": "\U0010ffff也"}, {"gloss": "也也"}]
    attach_ink(rows, data._receipt())
    added, missing, original = rows
    assert added["outside_fit_painter"] == ["Ａ"] and len(added["body_keys"]) == 1
    assert data.codh.digest(added["target_png_bytes"]) == added["target_png"]
    assert missing["target_missing"] == ["\U0010ffff"] and missing["body_keys"] == [
        None
    ]
    assert missing["target_png"] is None and missing["target_keys"][1] is not None
    assert (
        original["outside_fit_painter"] == []
        and original["target_keys"] == [added["target_keys"][1]] * 2
    )
