"""The head-only inference boundary must remove shape and metadata clues from other rows."""
from io import BytesIO

from PIL import Image, PngImagePlugin
import pytest

from ilm import derivative_ink as ink
from scripts.freeze_derivative_heads import ARMS, predict, verify_crop


def test_only_original_first_row_cells_are_accepted():
    page = ink.source("reader", "read", "-er", "look at a text")
    head = ink.answer("reader")
    assert verify_crop(page, head) == 6
    for wrong in [ink.answer("leader"), ink.answer("read"), ink.answer("readers"), page]:
        with pytest.raises(ValueError):
            verify_crop(page, wrong)
    with Image.open(BytesIO(head)) as img:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("hidden", "look at a text")
        output = BytesIO()
        img.save(output, format="PNG", pnginfo=metadata)
    with pytest.raises(ValueError, match="Metadata"):
        verify_crop(page, output.getvalue())


def test_methods_receive_the_same_standalone_image_and_own_arm_only():
    calls = []

    class Reader:
        def predict(self, png, arm):
            calls.append((arm, png))
            return {"method": arm}

    head = ink.answer("reader")
    readers = {arm: Reader() for arm in ARMS}
    got = predict(readers, head, 6)
    assert calls == [(arm, head) for arm in ARMS]
    assert [got[arm]["method"] for arm in ARMS] == list(ARMS)
    calls.clear()
    long_head = ink.answer("a" * 33)
    got = predict(readers, long_head, 33)
    assert calls == [(arm, long_head) for arm in ("joint", "literal")]
    assert got["nearest"]["status"] == got["program"]["status"] == "abstain"
