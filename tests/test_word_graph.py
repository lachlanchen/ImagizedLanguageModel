"""Keep public PNG inference, the free writer and the physical request comparator reproducible."""

from zipfile import ZipFile
import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import read_strip
from ilm.visual_lm.glyph_request_memory import RequestMemory
from scripts.etym.word_graph import MODEL, ROOT
from scripts.replay_dictionary_stream import unpack
from scripts.write_word_graph import GraphWriter
from scripts.write_word_graph_continuation import BookWriter


def test_public_card_preserves_original_outputs_after_rewording():
    torch.set_num_threads(2)
    folder = MODEL / "example"
    writer = GraphWriter()
    keys = [read_strip(folder / f"key{i}.png") for i in range(2)]
    values = [read_strip(folder / f"value{i}.png") for i in range(2)]
    head = read_strip(folder / "subject.png")
    for form in ("familiar", "new"):
        for i in range(2):
            q = read_strip(folder / f"q-{form}{i}.png")
            _, ink = writer.select(head, q, values, keys)
            assert np.array_equal(ink, read_strip(folder / f"out-{form}{i}.png"))


def test_free_writer_replays_published_raw_cells():
    torch.set_num_threads(2)
    with ZipFile(
        ROOT / "publication/ilm-nature/evidence/word_graph_continuations.zip"
    ) as z:
        prefix, expected = [unpack(z, f"0/{key}.png") for key in ("prefix", "actual")]
    assert np.array_equal(BookWriter().write(prefix, 16), expected)


def test_visual_fragments_distinguish_order_with_identical_glyph_counts():
    forward = np.stack([np.full((32, 32), i * 45, dtype=np.uint8) for i in range(1, 5)])
    reverse = forward[::-1]
    bank = RequestMemory([[forward], [reverse]])
    scores = bank.scores(forward)[:, 0]
    np.testing.assert_allclose(scores[:, 0], [1, 1])
    np.testing.assert_allclose(scores[:, 3], [1, 0])
