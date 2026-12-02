"""Exercise the released glyph-to-glyph interface and its causal boundary."""

from pathlib import Path

import numpy as np
import torch

from ilm.visual_lm.dictionary_stream import DictionaryStream, read_strip
from scripts.write_dictionary_stream import Writer

EXAMPLES = Path(__file__).resolve().parents[1] / "models/dictionary_stream/examples"


def test_two_image_requests_on_same_entry():
    reader = Writer()
    for lang in ("en", "zh"):
        page = read_strip(EXAMPLES / f"{lang}-entry.png")
        responses = []
        for intent in (1, 2):
            query = read_strip(EXAMPLES / f"{lang}-question-{intent}.png")
            expected = read_strip(EXAMPLES / f"{lang}-answer-{intent}.png")
            response = reader.answer(page, query)
            assert np.array_equal(response, expected)
            responses.append(response)
        assert not np.array_equal(*responses)


def test_next_glyph_is_independent_of_later_cells_and_qa_spans_are_valid():
    reader = Writer()
    page = read_strip(EXAMPLES / "en-entry.png")
    with torch.inference_mode():
        x = reader.net.optical(torch.from_numpy(page))[None]
        short = reader.net.language(x[:, :5])[0]
        full = reader.net.language(x)[0]
    torch.testing.assert_close(short, full[:, :5], atol=1e-5, rtol=1e-5)
    scores = torch.full((1, 4, 2), -80.0)
    scores[0, 1, 0] = scores[0, 0, 1] = 10.0
    scores[0, 3, 1] = 8.0
    assert DictionaryStream.choose(scores).tolist() == [[1, 3]]
