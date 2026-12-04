from hashlib import sha256

import numpy as np
from PIL import Image

from ilm.seal_gloss import canonical, optical
from ilm.seal_radical_posterior import (
    Eye,
    classifier_features,
    neighbors,
    optical_features,
    radical_distribution,
)
from scripts.fit_seal_radical_eye import ridge


def test_regions_preserve_locations_and_normalization():
    maps = np.zeros((9, 6, 6))
    maps[0, 1, 0] = 1
    regional = optical_features(maps.ravel())[0]
    slices = np.split(regional[324:], 4)
    assert np.allclose([x @ x for x in slices], [0.125, 0, 0.125, 0])
    features = classifier_features(np.ones((1, 96)) / np.sqrt(96), regional[None])[0]
    assert features.size == 1068
    assert np.isclose(features[:96] @ features[:96], 0.25)
    assert np.isclose(features[96:420] @ features[96:420], 0.25)


def test_exclusion_order_weighted_mass_and_blank():
    image = Image.new("L", (6, 6), 255)
    image.putpixel((1, 2), 0)
    mask = canonical(image)
    address = sha256(mask.tobytes()).hexdigest()
    n = 40
    info = dict(
        ids=[str(i) for i in range(n)],
        canonical=[address] + ["other"] * (n - 1),
        radicals=["A", "B", "C"],
        temperature=1,
        fraction=1,
    )
    fixed = np.repeat(optical(mask)[None], n, axis=0)
    prior = np.array([0.8, 0.19, 0.01])
    model = Eye(
        lambda m: np.zeros(96),
        info,
        fixed,
        np.zeros(n, dtype=int),
        np.zeros((1068, 3)),
        np.zeros(3),
        prior,
    )
    prediction = model.predict(image)
    assert prediction["nearest_id"] == "1" and [
        r["id"] for r in prediction["neighbors"]
    ] == list(map(str, range(1, 33)))
    assert sum(r["weight"] for r in prediction["neighbors"]) == 1
    assert min(prediction["radicals"].values()) > 0 and np.isclose(
        sum(prediction["radicals"].values()), 1
    )
    assert model.predict(Image.new("L", (12, 5), 255)) == dict(
        nearest_id=None, neighbors=[], radicals=dict(zip("ABC", prior))
    )
    indices, _ = neighbors(np.ones(2), np.array(["same", "same"]), "same")
    assert not len(indices)


def test_supervised_residual_and_extreme_scores():
    x = np.array([[1.0, 0], [1.0, 0.1], [0.0, 1], [0.1, 1.0]])
    y = np.array([0, 0, 1, 1])
    w, b, p = ridge(x, y, 2)
    probs = radical_distribution(x @ w + b, p, np.tile(p, (4, 1)), 0.1, 0.0)
    assert np.array_equal(probs.argmax(axis=1), y)
    prob = radical_distribution(np.array([1e3, -1e3]), p, p, 1 / 64, 0)
    assert np.isclose(prob.sum(), 1) and prob.min() > 0
