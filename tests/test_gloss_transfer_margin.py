"""Check the signed inequalities against two-by-two, row-normalized cosine scoring."""

import numpy as np


def normalize(rows):
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def margins(queries, glosses):
    scores = queries @ glosses.T
    return np.diag(scores) - np.diag(scores[:, ::-1])


def test_signed_transfer_matches_both_independent_cosine_choices():
    rng = np.random.default_rng(251)
    strict_outcomes = set()
    for _ in range(64):
        glosses = normalize(rng.normal(size=(2, 4)))
        teacher = glosses.copy()
        optical = normalize(rng.normal(size=(2, 4)))
        d = glosses[0] - glosses[1]
        directions = np.stack((d, -d))
        aligned = np.sum((optical - teacher) * directions, axis=1)
        before = margins(teacher, glosses)
        after = margins(optical, glosses)
        np.testing.assert_allclose(after - before, aligned, rtol=0, atol=2e-15)
        np.testing.assert_array_equal(after > 0, -before < aligned)
        budgets = np.linalg.norm(optical - teacher, axis=1) * np.linalg.norm(d)
        assert np.all(after[budgets < before] > 0)
        strict_outcomes.add(tuple(after > 0))
    assert len(strict_outcomes) == 4


def test_tie_distance_and_normalization_domain():
    glosses = np.eye(2)
    teacher = np.array([1.0, 0.0])
    d = glosses[0] - glosses[1]
    tie = teacher - (teacher @ d) / (d @ d) * d
    assert tie @ d == 0
    np.testing.assert_allclose(np.linalg.norm(tie - teacher), abs(teacher @ d) / np.linalg.norm(d))
    # The ambient closest tie need not be a unit embedding. Renormalizing a
    # nonzero tie keeps its score tied but can increase the distance.
    unit_tie = normalize(tie[None, :])[0]
    assert unit_tie @ d == 0
    assert np.linalg.norm(unit_tie - teacher) > np.linalg.norm(tie - teacher)
    antipodal = np.array([1.0, 0.0]) - np.array([-1.0, 0.0])
    np.testing.assert_array_equal(teacher - (teacher @ antipodal) / (antipodal @ antipodal) * antipodal, [0, 0])


def test_released_teacher_scorer_on_synthetic_vectors():
    from types import SimpleNamespace

    from scripts.etym.probe_bilingual_sentence_teacher import score

    rows = {"A": SimpleNamespace(zh="v1", en="u1", gloss="a"),
            "B": SimpleNamespace(zh="v2", en="u2", gloss="b")}
    strings = ["v1", "v2", "u1", "u2", "a", "b"]
    raw = np.array([[3, 0], [1, 1], [2, 1], [0, 3], [7, 0], [0, 5]], dtype=np.float32)
    spec = {"general": {}, "same_head": [{"head": "fixture", "ids": ["A", "B"]}]}
    _, stats, heads = score(spec, rows, strings, raw)
    vectors = normalize(raw.astype(np.float64))
    v, u, glosses = vectors[:2], vectors[2:4], vectors[4:]
    directions = np.stack((glosses[0] - glosses[1], glosses[1] - glosses[0]))
    change = np.sum((v - u) * directions, axis=1)

    def scored_margin(key):
        scores = np.array(heads[0]["scores"][key])
        return np.diag(scores) - np.diag(scores[:, ::-1])

    np.testing.assert_allclose(scored_margin("zh_gloss") - scored_margin("en_gloss"), change, atol=1e-15)
    assert stats["en_gloss"]["both_correct"] == 1
    assert stats["zh_gloss"]["both_correct"] == 0
    assert stats["zh_gloss"]["usage_ties"] == stats["zh_gloss"]["correct_assignment"] == 1
