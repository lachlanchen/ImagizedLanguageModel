import numpy as np
import torch

from scripts.resolve_visual_translation_ink import StripResolver
from scripts.write_duan_cross_font import InkAdapter
from scripts.etym import visual_translation_partition as data
from scripts.write_visual_usage import native


def test_nonblank_optical_rules_match_duan_and_blank_is_a_valid_cell():
    torch.set_num_threads(1)
    a = np.zeros((32, 32), np.uint8)
    a[3:21, 7:14] = 177
    tiles = [a.tobytes(), a.T.tobytes()]
    tiles.sort(key=data.corpus.digest)
    altered = [(np.frombuffer(b, np.uint8) // 2).tobytes() for b in tiles]
    sample = {data.corpus.digest(b): b for b in altered}
    mapped = StripResolver(tiles).map_tiles(sample)
    assert {k: v[0] for k, v in mapped.items()} == InkAdapter(tiles).map_tiles(sample)
    blank = bytes(1024)
    resolver = StripResolver(sorted([*tiles, blank], key=data.corpus.digest))
    k = data.corpus.digest(blank)
    assert resolver.map_tiles({k: blank})[k] == (k, 1)
    out = resolver.resolve(data.png([k], {k: blank}))
    assert native(out)[0] == (k,)
