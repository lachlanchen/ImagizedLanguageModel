import gzip

import numpy as np
import pytest
import torch

from ilm.visual_lm import duan_page as page
from ilm.visual_lm.duan_reader import DuanReader
from scripts.evaluate_duan_cross_font import coverage
from scripts.write_duan_cross_font import InkAdapter, score_image


def stripe(vertical, level=220):
    a = np.zeros((32, 32), np.uint8)
    a[7:25, 14:17] = level
    return (a if vertical else a.T).tobytes()


def test_image_only_mapping_preserves_target_face_and_glyph_order(tmp_path):
    torch.set_num_threads(1)
    tiles = sorted([stripe(True), stripe(False)], key=page.tile_key)
    with gzip.open(tmp_path / "ink.gz", "wb") as f:
        f.write(b"".join(tiles))
    adapter = InkAdapter.load(tmp_path / "ink.gz")
    source = [stripe(True, 200), stripe(False, 200)]
    keys = list(map(page.tile_key, source))
    palette = dict(zip(keys, source))
    assert adapter.map_tiles(palette) == dict(
        zip(keys, map(page.tile_key, [stripe(True), stripe(False)]))
    )
    assert adapter.map_tiles(palette) == InkAdapter(tiles).map_tiles(palette)
    clauses = [keys[:1], keys[1:]]
    model = DuanReader()
    with torch.no_grad():
        model.notes.weight.zero_()
        model.lexical.fill_(1)
    index, reply, logits = score_image(
        model,
        page.pack_page(clauses, palette),
        page.pack_note(keys[1:], palette),
        adapter,
    )
    assert index == 1 and logits[1] > logits[0]
    assert page.read_reply(reply) == (tuple(keys[1:]), {keys[1]: source[1]})
    with pytest.raises(ValueError):
        InkAdapter([tiles[0], tiles[0]])


def test_glyph_coverage_counts_unsupported_and_unseen_separately():
    glyphs = [
        dict(sans="a", serif="x", in_train=True, mapped="a", page=2, query=1),
        dict(sans="b", serif=None, in_train=False, mapped=None, page=1, query=0),
        dict(sans="c", serif="z", in_train=False, mapped="a", page=0, query=3),
    ]
    rows = [dict(unseen_page=True, unseen_query=True, page=None, note="ok")]
    result = coverage(glyphs, rows)
    assert result["affected_unsupported"] == 1
    assert result["supported_seen"]["exact"]["page_cells"] == 2
    assert result["supported_unseen"]["total"]["query_cells"] == 3
    assert result["unsupported"]["codepoints"] == 1
