"""Small native FIT corpora exercise all six word-reading routes."""

from collections import Counter
from types import SimpleNamespace

import numpy as np

from ilm import tla_contextual_reader as old
from ilm import tla_open_spelling as model
from scripts.qualify_tla_open_spelling import support
from test_tla_contextual_reader import image


def fixture():
    rows = []
    for i, (text, labels) in enumerate(
        (
            ("Q AB X", ("Q", "a", "X")),
            ("Q AB X", ("Q", "a", "X")),
            ("P BA Y", ("P", "b", "Y")),
            ("P BA Y", ("P", "b", "Y")),
            ("Q BC X", ("Q", "c", "X")),
        )
    ):
        png = image(text)
        words = []
        for pos, (slot, start, end, keys) in enumerate(old.decode(png)):
            label = labels[pos]
            words.append(
                SimpleNamespace(
                    id=f"r{i}/{pos}",
                    word=slot,
                    position=pos,
                    start=start,
                    end=end,
                    keys=keys,
                    form_sha256=old.form_key(keys),
                    lemma_id=label,
                    transliteration=label,
                    upos="N",
                    grammatical_gloss=str(i % 2),
                )
            )
        rows.append(SimpleNamespace(id=f"r{i}", component=str(i), png=png, words=words))
    base = old.fit(rows, {k: dict(status="lexical", wording=[k]) for k in "QXPYabc"})
    return model.OpenReader(model.build(rows, base), base)


def test_known_and_original_exact_and_top_eight_full_mass():
    r = fixture()
    input = image(" Q  ABZ X")
    both = r.predict_all(input)
    original = r.base.predict(input)["words"]
    for mode, returned in both.items():
        assert returned == r.predict(input, mode)
        assert (
            returned["words"][0] == original[0] and returned["words"][2] == original[2]
        )
        result = returned["words"][1]
        if mode == "abstain":
            assert result == original[1]
        else:
            assert result["status"] == "open_spelling" and result["start"] == 4
            assert result["candidate_count"] > len(result["candidates"]) == 8
            assert sum(c["p"] for c in result["candidates"]) < 1
            for k, v in result["predicted"].items():
                assert result["marginals"][k][0] == [v, result["confidence"][k]]
            assert result["dictionary"]["wording"] == [result["predicted"]["lemma_id"]]


def test_dense_scalar_backoff_and_marginals():
    r = fixture()
    words = [w[3] for w in old.decode(image("Q ABZ X"))]
    levels, ctx = r.features(words, 1)

    def blend(base, keys, alpha):
        if not keys:
            return base.copy()
        scores = np.zeros(len(base))
        weights = []
        for k in keys:
            p = r.postings[k]
            w = np.log1p(r.total / p.total)
            if k.startswith("c:"):
                w /= abs(int(k.split(":")[1]))
            weights.append(w)
            dense = np.zeros(len(base))
            dense[p.indices] = p.counts
            scores += w * (dense + alpha * base) / (p.total + alpha)
        return scores / sum(weights)

    opt = r.prior.copy()
    for views in levels:
        opt = blend(opt, views, 8)
    expected = opt * np.sqrt(blend(r.prior, ctx, 16) / r.prior)
    expected /= expected.sum()
    prob, _ = r.distributions(words, 1)["ordered"]
    np.testing.assert_allclose(prob, expected, rtol=1e-14)
    rn = r.predict(image("Q ABZ X"))["words"][1]
    actual = Counter()
    for p, a in zip(prob, r.analyses):
        actual[a[0]] += p
    assert (
        sorted(actual.items(), key=lambda x: (-x[1], x[0]))[0][0]
        == rn["predicted"]["lemma_id"]
    )


def test_ordered_and_bag_and_exact_tied_neighbors():
    r = fixture()
    a = r.predict_all(image("ABZ"))
    b = r.predict_all(image("BAZ"))
    assert a["bag"]["words"][0]["candidates"] == b["bag"]["words"][0]["candidates"]
    assert a["ordered"]["words"][0]["predicted"]["lemma_id"] == "a"
    assert b["ordered"]["words"][0]["predicted"]["lemma_id"] == "b"
    new = r.predict_all(image("ZZ"))  # Four one-sign and three two-sign forms all tie.
    near = new["nearest"]["words"][0]["evidence"]["nearest"]
    assert (near["distance"], near["tied_forms"]) == (2, 7)
    for m in ("ordered", "context_only", "bag"):
        assert (
            new[m]["words"][0]["predicted"] == new["frequency"]["words"][0]["predicted"]
        )
    distant = r.predict_all(image("ABZ X"))
    assert (
        distant["frequency"]["words"][0]["candidates"]
        == a["frequency"]["words"][0]["candidates"]
    )


def test_cross_component_and_own_spelling_exclusion():
    groups = {
        "L": Counter({("a", "0"): 3, ("a", "1"): 1, ("b", "0"): 2, ("c", "1"): 1})
    }
    result = support(groups, {"a": ("x", "y"), "b": ("z", "x"), "c": ("q",)})
    assert result["1"]["different_form"]["occurrences"] == 6
    assert result["1"]["different_form_and_component"]["occurrences"] == 3
    assert result["2"]["different_form"]["occurrences"] == 0
