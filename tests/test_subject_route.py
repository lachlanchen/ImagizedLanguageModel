"""Synthetic native bitmaps for the governing-subject estimator."""

from itertools import product
import pickle

import numpy as np
import pytest

from ilm.visual_lm import subject_route as sr
from ilm.visual_lm.subject_route import SubjectRouter


def ink(value):
    return bytes([value]) * 1024


def page(nonce, donor, donor_voice, child_voice, kind):
    # Two possible donors change places. A linking shape can also precede
    # an overt nominal prefix, in which case the child takes the direct path.
    words = [nonce, 11, 31, 51, 11, 31, 51, 61, 11 + child_voice, 41, 71]
    words[donor] = 21
    words[donor - 1] = 11 + donor_voice
    if kind == "content":
        words[7] = 62
    if kind == "nominal":
        words[8] = 63
    return tuple(map(ink, words))


def examples():
    for nonce, d, dr, cr, kind in product(
        range(80, 96), (2, 5), (0, 1), (0, 1), ("route", "content", "nominal")
    ):
        words = page(nonce, d, dr, cr, kind)
        if kind == "route":
            yield words, 9, d, dr, cr
        else:
            yield words, 9, len(words), None, None


@pytest.fixture(scope="module", params=[False, True], ids=["ink", "geometry"])
def router(request):
    return SubjectRouter.fit(examples(), geometry=request.param)


def test_gate_donor_voices_and_geometry_invariance(router):
    for d, dr, cr in product((2, 5), (0, 1), (0, 1)):
        by_kind = [router.route(page(110, d, dr, cr, kind), 9)
                   for kind in ("route", "content", "nominal")]
        for donor, donor_role, child_role, mass in by_kind:
            assert mass.shape == (12,)
            assert mass[9] == 0
            assert np.all(mass >= 0)
            assert mass.sum() == pytest.approx(1.)
            assert mass.argmax() == (11 if donor is None else donor)
            if donor is None:
                assert donor_role is child_role is None
        if router.geometry:
            for result in by_kind:
                np.testing.assert_array_equal(result[3], by_kind[0][3])
                assert result[:3] == (None, None, None)
                # Every page has the same geometry. Recover the original training prevalence.
                assert result[3][-1] == pytest.approx(2 / 3)
        else:
            assert by_kind[0][:3] == (d, dr, cr)
            assert all(result[:3] == (None, None, None) for result in by_kind[1:])


def test_atomic_exact_restore(router, tmp_path):
    path = tmp_path / "nested" / "router"
    path.parent.mkdir()
    path.write_bytes(b"previous")
    router.save(path)
    restored = SubjectRouter.load(path)
    for kind in ("route", "content", "nominal"):
        words = page(123, 2, 1, 0, kind)
        first = router.route(words, 9)
        second = restored.route(words, 9)
        assert second[:3] == first[:3]
        np.testing.assert_array_equal(second[3], first[3])
    assert list(path.parent.iterdir()) == [path]


def test_rightward_donor_and_partial_voice_labels():
    words = (ink(1), ink(2))
    # The sole known role is the donor's. Training can use it without imputing the child.
    model = SubjectRouter.fit([(words, 0, 1, 1, None)])
    d, dr, cr, mass = model.route((ink(3), ink(4)), 0)
    assert (d, dr, cr) == (1, 1, 1)
    np.testing.assert_array_equal(mass, [0, 1, 0])
    result = model.route(words[:1], 0)
    assert result[:3] == (None, None, None)
    np.testing.assert_array_equal(result[3], [0, 1])


def test_missing_roles_uniform_choice_and_direct_only():
    words = (ink(1), ink(2), ink(3))
    model = SubjectRouter.fit([(words, 1, 2, None, None)])
    result = model.route(words, 1)
    assert result[:3] == (0, 0, 0)
    np.testing.assert_array_equal(result[3], [.5, 0, .5, 0])
    direct = SubjectRouter.fit([(words, 1, 3, None, None)])
    result = direct.route(words, 2)
    assert result[:3] == (None, None, None)
    np.testing.assert_array_equal(result[3], [0, 0, 0, 1])


def test_counts_exclude_same_page_fold_and_back_off():
    # Two occurrences of the same image lie between endpoints. The second
    # event has the same pictured page but marks a different predicate.
    image = ink(2) + ink(3) + ink(4)
    words = (ink(1), image, image, ink(5))
    rows = [(words, 3, 0, None, 1), (words, 0, 4, None, None)]
    events, lexicon, endings, last = sr._read(rows, False)
    fold = events[0].fold
    repeated = events[0].words[1]
    assert events[1].fold == fold
    counts = sr._counts(events, len(lexicon.whole))
    assert counts[fold, repeated, 0] == 4
    assert counts[fold, repeated, 5] == 2
    assert counts[fold, repeated, 4] == counts[fold, repeated, 11] == 1
    assert counts[fold, :, 12].sum() == 0
    tables, _ = sr._fit_optics(events, lexicon, endings, last)
    assert not np.any(tables[fold].page(sr._ink(words))[0])
    optics = tables[(fold + 1) % 4]
    assert optics.rates[0][repeated, 4] > 0
    unseen = [ink(9) + image[1024:], ink(9) + ink(8) + ink(4), ink(10)]
    rates, _ = optics.page(sr._ink(unseen))
    np.testing.assert_array_equal(rates[0], optics.rates[1][endings[repeated]])
    np.testing.assert_array_equal(rates[1], optics.rates[2][last[endings[repeated]]])
    np.testing.assert_array_equal(rates[2], optics.rates[3])


def test_interval_and_sampling():
    values = np.arange(15).reshape(5, 3)
    idx = np.arange(5)
    for anchor in idx:
        sums, maxima = sr._between(values, anchor, idx)
        for j in idx:
            lo, hi = sorted((j, anchor))
            interior = values[lo + 1:hi]
            np.testing.assert_array_equal(sums[j], interior.sum(axis=0))
            np.testing.assert_array_equal(maxima[j], interior.max(axis=0, initial=0))
    event = sr._Event(range(43), 5, 40, 0, 1, 0)
    endpoints, weights = sr._sample(event, np.random.default_rng(3))
    assert endpoints[0] == 40 and weights[0] == 1
    assert len(set(endpoints)) == 13 and 5 not in endpoints
    np.testing.assert_allclose(weights[1:], 41 / 12)


@pytest.mark.parametrize("geometry", [False, True])
def test_invalid_inputs(geometry):
    words = (ink(1), ink(2))
    for row in [
        (words, 0, 0, None, None), (words, 0, 3, None, None),
        (words, 2, 1, 1, 0), (words, 0, 1, 2, 0), (words, 0, 1, None, -1),
        ((), 0, 0, None, None), ((b"bad",), 0, 1, None, None),
    ]:
        with pytest.raises(ValueError):
            SubjectRouter.fit([row], geometry=geometry)
    with pytest.raises(ValueError):
        SubjectRouter.fit([], geometry=geometry)
    model = SubjectRouter.fit([(words, 0, 2, None, None)], geometry=geometry)
    with pytest.raises(ValueError):
        model.route(words, -1)


def test_wrong_artifact(tmp_path):
    path = tmp_path / "other"
    path.write_bytes(pickle.dumps({}))
    with pytest.raises(ValueError, match="SubjectRouter"):
        SubjectRouter.load(path)
