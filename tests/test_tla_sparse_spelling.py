"""Independent decision and numerical fixtures for the ordered backoff sidecar."""

import numpy as np

from ilm.tla_contextual_reader import decode
from ilm.tla_sparse_spelling import SparseJoin, SparseOpenReader
from test_tla_open_spelling import fixture, image


def test_ordered_records_and_empty_posting_prior_ties():
    reader = fixture()
    side = SparseOpenReader(reader)
    for text in ("", "AB", "Q  ABZ X", "BAZ", "ZZ", "ZZ YY"):
        png = image(text)
        assert side.predict(png) == reader.predict(png)
    words = [loc[3] for loc in decode(image("ZZ"))]
    joined = side.join(words, 0)
    assert not len(joined.active) and joined.prior_scale == 1
    p, z, _, _, proof = side.rank(joined)
    assert np.array_equal(p, reader.distributions(words, 0)["ordered"][0])
    assert z == reader.prior.sum()
    assert proof["joint"]["extra"] > 0  # eighth place tied with omitted priors


def test_partially_touched_lemma_can_beat_joint_winner():
    reader = fixture()
    side = SparseOpenReader(reader)
    # c has a single winning tuple. P combines its corrected tuple with a
    # completely unposted sibling whose baseline weight tips the marginal.
    joined = SparseJoin(
        np.array([0, 12]),
        np.array([3.8, 4.2]),
        side.counts.astype(float),
        float(reader.total),
        2,
        {},
    )
    prob, _, top, marginals, _ = side.rank(joined)
    exact = reader.record({}, prob, {})
    assert top[0] == 12 and marginals["lemma_id"][0][0] == "P"
    assert marginals == exact["marginals"]
