"""Exercise the public page reader, autonomous output, raw copying and source-row access."""

from pathlib import Path
import numpy as np
import pytest
import torch
from ilm.visual_lm.dictionary_stream import read_strip
from scripts.write_lexical_clause import read_page
from scripts.write_pictured_origin_prose import load

ROOT = Path(__file__).resolve().parents[1] / "models/pictured_origin_prose"


@pytest.mark.parametrize("role", ["first", "first-exact"])
def test_raw_page_to_reply(role):
    torch.set_num_threads(1)
    net = load(ROOT / "repeated.safetensors")
    folder = ROOT / "examples" / role
    _, keys, values = read_page(folder / "page.png")
    q = read_strip(folder / "question.png")
    y, path = net.write(q, keys, values)
    assert np.array_equal(y, read_strip(folder / "actual.png")) and path[-1] == 0
    assert len({v for v in path if v >= net.copy_start}) >= 2
    y2, _ = net.write(q, list(reversed(keys)), list(reversed(values)))
    assert np.array_equal(y, y2)


def test_restricted_model_sees_one_value():
    torch.set_num_threads(1)
    net = load(ROOT / "once.safetensors")
    folder = ROOT / "examples/first"
    _, keys, values = read_page(folder / "page.png")
    q = read_strip(folder / "question.png")
    y, path = net.write(q, keys, values)
    consulted = {v - net.copy_start for v in path if v >= net.copy_start}
    assert len(consulted) == 1
    i = next(i for i in range(len(keys)) if i not in consulted)
    values[i] = np.random.default_rng(13).integers(0, 256, (2, 32, 32), dtype=np.uint8)
    changed, _ = net.write(q, keys, values)
    assert np.array_equal(changed, y)
