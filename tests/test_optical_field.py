import numpy as np

from ilm.visual_lm.optical_field import (
    Alphabet,
    LocalLaw,
    field_features,
    histories,
    last_features,
)
from scripts.evaluate_optical_field import words


def test_field_training_and_incremental_features_agree_including_padding():
    rng = np.random.default_rng(451)
    alpha = Alphabet(rng.integers(0, 256, (9, 128), dtype=np.uint8))
    seq = rng.integers(0, 9, 405)
    for horizon in (5, 256):
        full = field_features(seq, alpha, horizon)
        for end in (1, 4, 5, 6, 255, 256, 257, 405):
            cropped = seq[max(0, end - 256) : end]
            padded = np.pad(cropped, (256 - len(cropped), 0), constant_values=-1)
            np.testing.assert_allclose(
                last_features(padded[None], alpha, horizon)[0], full[end - 1], atol=2e-6
            )


def test_optical_backoff_uses_only_preceding_cells_and_survives_reload(tmp_path):
    seq = np.tile(np.array([1, 2, 3, 4, 5, 6, 7], np.int64), 12)
    file = tmp_path / "counts.npz"
    law = LocalLaw.fit([seq], 8, file)
    rows = law.lookup(histories(seq))
    np.testing.assert_array_equal(law.logp[rows].argmax(1), seq[5:])
    np.testing.assert_allclose(np.exp(law.logp).sum(1), 1, atol=2e-6)
    assert rows[0] == LocalLaw.load(file).lookup(np.array([[1, 2, 3, 4, 5]]))[0]


def test_initial_punctuation_only_disqualifies_exact_prefix_score():
    assert words("!red sky red sky red sky ", False) == []
    assert words("!red sky red sky red sky ", False, False) == ["red", "sky"] * 3
    assert words("red sk", False) == ["red"]
    assert words("red sky", True) == ["red", "sky"]
