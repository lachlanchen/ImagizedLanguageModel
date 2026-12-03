from hashlib import sha256

import numpy as np
from safetensors.torch import save_model
import torch

from ilm.visual_lm.duan_page import pack_note, pack_page, pack_reply
from ilm.visual_lm.duan_reader import DuanReader, NoteExample, encode, overlap
from scripts.write_duan_commentary import read_answer, restore


def specimens():
    tiles = []
    for i in range(4):
        pixels = np.zeros((32, 32), dtype=np.uint8)
        pixels[i + 3 : i + 7, 9:18] = 200
        tiles.append(pixels.tobytes())
    return {sha256(tile).hexdigest(): tile for tile in tiles}


def test_occurrence_cosines_distinguish_swapped_neighbours():
    a, b, c, _ = specimens()
    q = encode((a, b, c))
    np.testing.assert_allclose(overlap(q, encode((c, b, a))), [1, 0], atol=1e-6)
    np.testing.assert_allclose(overlap(q, q), [1, 1], atol=1e-6)
    np.testing.assert_allclose(overlap(encode((a,)), encode((b,))), [0, 0], atol=1e-6)


def test_padding_cannot_win_and_clause_reordering_permutes_scores():
    torch.manual_seed(15)
    a, b, c, d = specimens()
    clauses = tuple(encode(k) for k in ((b, c), (d, a), (c, a, b)))
    x = NoteExample.prepare(encode((a, b)), clauses)
    y = NoteExample.prepare(encode((c,)), clauses[1:])
    model = DuanReader()
    scores = model([x, y])
    assert scores.shape == (2, 3) and scores[1, 2].item() == -np.inf
    flip = NoteExample.prepare(x.query, clauses[::-1])
    torch.testing.assert_close(model([flip])[0], scores[0].flip(0))
    loss = model.loss([x, y], [1, 0])
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() and (p.grad != 0).any() for p in model.parameters()
    )


def test_reloaded_png_prediction_preserves_actual_source_ink(tmp_path):
    torch.set_num_threads(1)
    pal = specimens()
    a, b, c, d = pal
    clauses = [(a, b), (c, d)]
    page = pack_page(clauses, pal)
    q = pack_note((c, d, c), pal)
    model = DuanReader()
    path = tmp_path / "weights.safetensors"
    save_model(model, str(path))
    restored = restore(path)
    for arm in ("learned", "first", "lexical"):
        index, image = read_answer(restored, page, q, arm)
        assert index == read_answer(model, page, q, arm)[0]
        if arm == "lexical":
            assert index == 1
        np.testing.assert_array_equal(image, pack_reply(clauses[index], pal))
