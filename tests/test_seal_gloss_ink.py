from hashlib import sha256
from io import BytesIO
import json
from shutil import copytree

from PIL import Image
import pytest
from ilm.seal_gloss_ink import DEFAULT, CELL, Ink, UnsupportedInk


def test_physical_aliases_and_missing_positions():
    raw = b"\x7f" + bytes(CELL**2 - 1)
    k = sha256(raw).hexdigest()
    painter = Ink({"甲": k, "乙": k}, {k: raw})
    assert painter.coverage("甲?乙?") == dict(
        supported=False,
        missing=["?"],
        keys=[k, None, k, None],
        ambiguous={"甲": ["乙", "甲"], "乙": ["乙", "甲"]},
    )
    assert painter.render("甲乙") == painter.render("乙甲")
    with pytest.raises(UnsupportedInk) as exc:
        painter.render("?甲?")
    assert exc.value.missing == ["?"]


def test_real_extensions_order_and_empty():
    painter = Ink.load()
    rare = next(c for c in painter.keys if ord(c) > 0xFFFF)
    text = rare + "也" + rare
    with Image.open(BytesIO(painter.render(text))) as im:
        assert (im.mode, im.size) == ("L", (96, 32))
        for i, c in enumerate(text):
            assert (
                sha256(
                    bytes(
                        255 - x
                        for x in im.crop((32 * i, 0, 32 * (i + 1), 32)).tobytes()
                    )
                ).hexdigest()
                == painter.keys[c]
            )
    with Image.open(BytesIO(painter.render(""))) as empty:
        assert empty.size == (1, 32) and empty.getextrema() == (255, 255)


def test_restored_assets_are_authenticated(tmp_path):
    target = tmp_path / "ink"
    copytree(DEFAULT, target)
    with pytest.raises(ValueError, match="manifest"):
        Ink.load(target, expected_sha256="0" * 64)
    meta = json.loads((target / "manifest.json").read_bytes())
    assert "tiles.bin.gz" in meta["files"]
    with (target / "tiles.bin.gz").open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="asset"):
        Ink.load(target)
