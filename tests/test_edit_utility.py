from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.edit_utility import EditUtility, ProposalSet, proposals
from ilm.visual_lm.standalone_page import unpack
from ilm.visual_lm.standalone_sentence import Page
from scripts.write_context_span_writer import MODEL, restore


def test_weighted_fit_matches_augmented_least_squares_and_reload(tmp_path):
    x = np.array([[3, 0], [3, 2], [3, 3], [3, 7]], dtype=float)
    y = np.array([-1, 1, 0, 1])
    w = np.array([1, 5, 2, 7], dtype=float)
    model = EditUtility.fit(x, y, w)
    sw = np.sqrt(w / w.sum())
    z = (x - model.mean) / model.scale
    design = np.column_stack((z, np.ones(len(x)))) * sw[:, None]
    penalty = np.column_stack((0.1 * np.eye(2), np.zeros(2)))
    expected = np.linalg.lstsq(
        np.vstack([design, penalty]), np.r_[sw * y, 0, 0], rcond=None
    )[0]
    np.testing.assert_allclose(np.r_[model.coef, model.intercept], expected, atol=1e-12)
    path = tmp_path / "head.npz"
    model.save(path)
    restored = EditUtility.load(path)
    np.testing.assert_array_equal(restored.coef, model.coef)
    np.testing.assert_array_equal(restored.mean, model.mean)
    assert restored.intercept == model.intercept


def test_zero_value_keeps_positive_ties_use_original_order():
    choices = (("s",), ("a",), ("b",))

    def panel(values, winner):
        return ProposalSet(
            choices, choices[winner], np.array(values).reshape(3, 1), np.zeros(3)
        )

    model = EditUtility(np.zeros(1), np.ones(1), np.ones(1), 0.0)
    indifferent = panel([99, 0, -1], 1)
    assert (
        model.choose(indifferent)
        == model.choose(indifferent, restricted=True)
        == choices[0]
    )
    alternative = panel([99, -1, 1], 1)
    assert model.choose(alternative) == choices[2]
    assert model.choose(alternative, restricted=True) == choices[0]
    tied = panel([99, 1, 1], 2)
    assert (
        model.choose(tied) == choices[1]
        and model.choose(tied, restricted=True) == choices[2]
    )


def test_proposals_use_pixels_and_preserve_the_parent_decision():
    torch.set_num_threads(1)
    net = restore(MODEL)
    with Image.open(Path(MODEL).parent / "examples/gain/source.png") as image:
        page, palette = unpack(image)
    got = proposals(net, page, palette)
    assert (got.winner, got.candidates) == net.write(net.prepare(page, palette))
    assert got.candidates[0] == page.sentence
    assert got.winner == got.candidates[np.argmax(got.logp)]
    assert np.isfinite(got.features).all() and np.all(got.features[0] == 0)
    names = {key: f"opaque-{i}" for i, key in enumerate(palette)}
    renamed = Page(
        **{f: tuple(names[k] for k in words) for f, words in vars(page).items()}
    )
    other = proposals(net, renamed, {names[k]: v for k, v in palette.items()})
    np.testing.assert_array_equal(other.logp, got.logp)
    np.testing.assert_array_equal(other.features, got.features)
