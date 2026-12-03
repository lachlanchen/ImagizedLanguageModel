import math

import numpy as np
import pytest

from ilm.spatial_ink import BINS, PIXELS, SpatialInk, TOTAL, arrays


def test_context_uses_only_three_preceding_neighbours():
    raw = bytes(range(256)) * 4
    contexts, _ = arrays(raw)
    for k, code in enumerate(contexts):
        r, c = divmod(k, 32)
        left = int(BINS[raw[k - 1]]) if c else 4
        above = int(BINS[raw[k - 32]]) if r else 4
        corner = int(BINS[raw[k - 33]]) if r and c else 4
        assert code == (5 * left + above) * 5 + corner


def test_roundtrip_and_upper_bound():
    rng = np.random.default_rng(127)
    images = [
        bytes(PIXELS),
        bytes([255]) * PIXELS,
        bytes(range(256)) * 4,
        rng.bytes(PIXELS),
        bytes(PIXELS - 1) + b"\x01",
        b"\x01" + bytes(PIXELS - 1),
    ]
    model = SpatialInk.fit(
        ((v, i + 1) for i, v in enumerate(images[:3])), np.full(256, 1 / 256)
    )
    assert np.all(model.frequencies.sum(axis=1) == TOTAL)
    assert np.all(model.frequencies > 0)
    for raw in images:
        wire = model.encode(raw)
        assert model.decode(wire) == raw
        assert abs(8 * len(wire) + model.log_mass(raw)) < 12
        if any(raw):
            assert model.log_mass(raw) <= model.first_ink_log_bound()
        with pytest.raises(ValueError):
            model.decode(wire + bytes(1))
    uniform = SpatialInk(np.full((125, 256), 256))
    assert math.isclose(uniform.first_ink_log_bound(), -8)
    assert uniform.log_mass(images[-1]) == -8192
