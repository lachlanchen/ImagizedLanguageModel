from hashlib import sha256
from math import isclose, log2

import numpy as np

from ilm.spatial_ink import SpatialInk
from ilm.visual_lm.duan_visible_copy import Model, Source, plus
from ilm.visual_lm.duan_writer import GlyphWriter


def test_contextual_copy_and_sequence_probability():
    blobs = [bytes([0] * 1023 + [v]) for v in range(1, 5)]
    palette = {sha256(blob).hexdigest(): blob for blob in blobs}
    a, b, c, unseen = palette
    w = GlyphWriter([((a,), (a, b)), ((b,), (a, c))], palette)
    uniform = SpatialInk(np.full((125, 256), 256))
    model = Model(w, uniform, 1.0)
    pictured = (a, b, a, b, unseen, a, c)
    src = Source(model, pictured, palette)
    assert src.components((a, b))[2] == {a: 1, unseen: 1}
    assert src.components((None, a))[2] == {b: 2, c: 1}
    assert src.components((None, None))[2][a] == 3
    bits = src.note((a, b, unseen, c), palette, pictured, "full")
    assert bits["counts"]["unseen_visible"] == 1
    assert bits["global_bits"] > 8192
    assert bits["total_bits"] < 40
    assert isclose(
        bits["total_bits"], 1 - plus(-bits["global_bits"], -bits["alternative_bits"])
    )
    # Independent search over all seen signs, EOS and visible novel ink.
    for mode in ("global", "no_copy", "full"):
        actual, stop = src.generate(mode)
        history = (None, None)
        wg = wr = -1.0
        for observed in (*actual, None) if stop == "eos" else actual:
            candidates = [None, *sorted(palette)]
            scores = [
                src.scores(src.components(history), k, palette, mode)
                for k in candidates
            ]
            weight = [plus(wg + g, wr + r) for g, r in scores]
            i = weight.index(max(weight))
            assert observed == candidates[i]
            wg += scores[i][0] - weight[i]
            wr += scores[i][1] - weight[i]
            history = (history[-1], observed)
    assert log2(2) == plus(0, 0)
