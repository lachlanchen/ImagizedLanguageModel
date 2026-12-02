"""Public CPU inference, unencoded copy and physical boundaries."""

from pathlib import Path
import numpy as np
import pytest
import torch
from ilm.visual_lm.dictionary_stream import read_strip
from ilm.visual_lm.lexical_clause import STOP
from scripts.write_lexical_clause import load, read_page, pack_page

MODEL = Path(__file__).resolve().parents[1] / "models/lexical_clause"


@pytest.fixture(scope="module")
def net():
    torch.set_num_threads(2)
    return load(MODEL / "localized.safetensors")


@pytest.mark.parametrize(
    "example",
    ["fresh-direct-1", "fresh-scope-0", "historical-scope-1", "historical-scope-0"],
)
def test_released_pixels(net, example):
    case = MODEL / "examples" / example
    head, keys, values = read_page(case / "page.png")
    for j in (0, 1):
        image, row, path = net.answer(
            head, read_strip(case / f"q{j}.png"), keys, values
        )
        assert path[-1] == STOP and np.array_equal(
            image, read_strip(case / f"actual{j}.png")
        )
        if example.endswith("-1"):
            assert np.array_equal(image, read_strip(case / f"reference{j}.png"))
        # Any source bitmap may travel along the selected value path, even if it has no font code.
        glyph = np.random.default_rng(112 + j).integers(
            0, 256, (1, 32, 32), dtype=np.uint8
        )
        changed = values.copy()
        changed[row] = glyph
        edited, choice, actions = net.answer(
            head, read_strip(case / f"q{j}.png"), keys, changed
        )
        assert (
            row == choice
            and path == actions
            and any(np.array_equal(v, glyph[0]) for v in edited)
        )


def test_page_layout(tmp_path):
    with pytest.raises(ValueError):
        pack_page(np.zeros((1, 32, 32), np.uint8), [], [])
    case = MODEL / "examples/fresh-direct-1"
    head, keys, vals = read_page(case / "page.png")
    page = tmp_path / "page.png"
    pack_page(head, keys, vals).save(page)
    h, k, v = read_page(page)
    assert np.array_equal(h, head)
    assert all(np.array_equal(a, b) for a, b in zip(keys + vals, k + v, strict=True))
