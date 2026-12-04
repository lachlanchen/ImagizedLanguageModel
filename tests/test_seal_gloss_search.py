from hashlib import sha256

import numpy as np
from PIL import Image
from torch import nn

from ilm.seal_gloss import canonical
from ilm.seal_gloss_reader import SealReader, dots
from ilm.seal_gloss_search import SealSearch, order_independent_dot


def fixture():
    im = Image.fromarray(np.array([[255, 255, 255], [255, 0, 255]], dtype=np.uint8))
    mask = canonical(im)
    same = sha256(mask.tobytes()).hexdigest()
    rows = [dict(ref=str(i), head=h, closed=i in (0, 1, 3, 4),
                 canonical_sha256=same if i in (0, 1) else str(i))
            for i, h in enumerate("abccde")]
    data = dict(rows=rows, entries={c: dict(gloss=g, text=c+"。", id=c)
                                    for c, g in zip("abcde", "wxXYZ")}, frequency="a")
    data["entries"]["d"]["gloss"] = data["entries"]["c"]["gloss"]
    f = np.zeros((6, 324), dtype=np.float32)
    e = np.zeros((6, 96), dtype=np.float32)
    f[:, 0] = [2, 2, 1, 1, 1, 0]
    bits = np.tile(np.packbits(mask), (6, 1))
    r = SealReader(nn.Identity(), data, bits, f, e)
    q = np.zeros(324, np.float32)
    q[0] = 1
    v = e[0].copy()
    v[0] = 1
    r.query_vectors = lambda _: (q, v)
    return r, im, q, v


def test_literal_ties_aliases_and_eligible_address_order():
    r, im, q, v = fixture()
    index = SealSearch(r)
    allowed = r.hashes != sha256(canonical(im).tobytes()).hexdigest()
    result = index.search(q, v, allowed)
    assert result.dense_reason == "overlapping_scores"
    assert result.winners["open"].tolist() == [2, 3, 4]
    assert result.winners["closed"].tolist() == [3, 4]
    assert result.possible_heads["open"] == ("c", "d")
    assert result.possible_glosses["open"] == ("X",)
    assert index.read(im) == r.read(im)
    assert index.read(im)["excluded"] == 2
    r.entries["d"]["gloss"] = "other"
    assert index.search(q, v, allowed).possible_glosses["closed"] == ("X", "other")
    empty = index.search(q, v, np.zeros(len(allowed), dtype=bool))
    assert empty.winners["open"].size == 0 and empty.scores["closed"] is None
    white = Image.new("L", (3, 3), 255)
    assert index.read(white) == r.read(white)


def test_numerically_close_references_and_order_independent_partial_sums():
    r, _, q, v = fixture()
    r.embeddings[4, 0] = 2**-35
    result = SealSearch(r).search(q, v, np.array([0, 0, 1, 1, 1, 1], dtype=bool))
    assert result.dense_reason == "overlapping_scores"
    assert result.winners["open"].tolist() == [4]
    assert result.scores["open"] == 0.5 * (1 + 2**-35)
    assert order_independent_dot(q, q)
    q[1] = 2**-60
    assert not order_independent_dot(q, q)


def test_enclosures_keep_dense_ties_over_signed_embeddings_and_scope_masks():
    r, _, _, _ = fixture()
    rng = np.random.default_rng(484)
    r.fixed[:] = rng.random(r.fixed.shape, dtype=np.float32)
    r.embeddings[:] = rng.normal(size=r.embeddings.shape) * .1
    index = SealSearch(r)
    for _ in range(32):
        q = rng.random(324, dtype=np.float32)
        v = rng.normal(size=96).astype(np.float32) * .1
        allow = rng.random(len(r.rows)) > .3
        dense = (dots(r.embeddings, v) + dots(r.fixed, q)) * .5
        result = index.search(q, v, allow)
        for name, keep in (("open", allow), ("closed", allow & r.closed)):
            if keep.any():
                top = max(dense[keep])
                assert result.scores[name] == top
                assert np.array_equal(result.winners[name], np.flatnonzero(keep & (dense == top)))


def test_certified_winner_can_still_require_the_full_unrounded_score():
    r, _, q, v = fixture()
    q[1] = 2**-60
    r.fixed[2] = q
    allow = np.array([0, 0, 1, 0, 0, 1], dtype=bool)
    index = SealSearch(r)
    strict = index.search(q, v, allow)
    compact = index.search(q, v, allow, strict=False)
    assert strict.winners["open"].tolist() == compact.winners["open"].tolist() == [2]
    assert strict.dense_reason == "unrounded_score" and compact.dense_reason is None
    assert strict.scores["open"] == float(dots(r.fixed, q)[2]) * 0.5
