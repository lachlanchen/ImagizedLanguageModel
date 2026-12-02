"""Check request polarity and exact source-pixel copying through public inference."""

from pathlib import Path

import numpy as np
import pytest
import torch

from ilm.visual_lm.dictionary_stream import read_strip
from scripts.write_word_graph import GraphWriter


def test_fresh_headword_replays_and_exchanged_page_changes_answer_pixels():
    torch.set_num_threads(2)
    folder = Path(__file__).resolve().parents[1] / "models/lexical_request/example"

    def pic(name):
        return read_strip(folder / f"{name}.png")

    writer = GraphWriter()
    keys = [pic("key0"), pic("key1")]
    targets = [pic("value0"), pic("value1")]
    for j in range(2):
        q = pic(f"q{j}")
        i, out = writer.select(pic("head"), q, targets, keys, "paired-visual")
        assert np.array_equal(out, pic(f"actual{j}"))
        ii, rev = writer.select(
            pic("head"), q, targets[::-1], keys[::-1], "paired-visual"
        )
        assert ii == 1 - i and np.array_equal(rev, out)
        _, donor = writer.select(pic("head"), q, targets[::-1], keys, "paired-visual")
        assert np.array_equal(donor, targets[1 - i])
    with pytest.raises(ValueError):
        writer.select(pic("head"), q, targets, None, "paired-visual")
