from contextlib import contextmanager

import numpy as np
import pytest

from scripts.etym import cache_bilingual_sentence_targets as cache
from scripts.etym.probe_bilingual_sentence_teacher import paired_metrics


def test_ambiguous_gloss_and_assignment():
    scores = np.array([[[0.7, 0.4], [0.8, 0.6]], [[0.2, 0.2], [0.45, 0.45]]])
    r = paired_metrics(scores)
    assert (
        r["strict_correct"],
        r["both_correct"],
        r["correct_assignment"],
        r["assignment_ties"],
        r["usage_ties"],
    ) == (1, 0, 1, 1, 2)


def test_exact_string_dedup_preserves_base_indices():
    keys, texts, base = cache.indexed_texts(
        [("a", "word"), ("b", "Word"), ("c", "word"), ("d", "longest")],
        [cache.hash_text("word")],
    )
    assert texts == ["Word", "longest"]
    assert keys == [cache.hash_text(s) for s in texts]
    assert base == {cache.hash_text("word"): 0}


def test_atomic_resume_lookup_and_bound_gloss_overlay(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "SHARD", 2)
    model = tmp_path / "mock-encoder"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(cache.pilot, "teacher", lambda: model)
    monkeypatch.setattr(cache.pilot, "WEIGHT_SHA", cache.H(model))
    fixtures = {
        "translation": [("t/0", "a"), ("t/1", "bb"), ("t/2", "ccc"), ("t/3", "a")],
        "gloss": [("g/0", "bb"), ("g/1", "dddd")],
    }

    def make_plan(kind, base_keys=()):
        labels = fixtures[kind]
        keys, strings, base = cache.indexed_texts(labels, base_keys)
        mapped = []
        for rid, text in labels:
            h = cache.hash_text(text)
            table, index = (
                ("translation", base[h]) if h in base else (kind, keys.index(h))
            )
            mapped.append(dict(id=rid, table=table, index=index))
        return keys, strings, mapped

    monkeypatch.setattr(cache, "make_plan", make_plan)
    cache.prepare(tmp_path, "translation")
    cache.prepare(tmp_path, "gloss")

    def p(kind):
        return cache.H(tmp_path / kind / "plan/manifest.json")

    enabled = {"fail": True}
    calls = []

    @contextmanager
    def backend(*_):
        def vectors(texts):
            calls.extend(texts)
            if enabled["fail"] and "ccc" in texts:
                raise TimeoutError("Interrupted")
            return [
                np.arange(1, cache.DIM + 1, dtype=float) * len(t) + 1 for t in texts
            ]

        yield vectors

    monkeypatch.setattr(cache, "backend", backend)
    settings = cache.Settings("cpu", 1, 1, model)
    with pytest.raises(TimeoutError):
        cache.encode(tmp_path, "translation", settings, p("translation"), 30)
    assert (tmp_path / "translation/shards/0000000/receipt.json").exists()
    assert not (tmp_path / "translation/complete.json").exists()
    with pytest.raises(ValueError, match="mix embedding"):
        cache.encode(
            tmp_path,
            "translation",
            cache.Settings("cpu", 2, 1, model),
            p("translation"),
            30,
        )
    enabled["fail"] = False
    calls.clear()
    cache.encode(tmp_path, "translation", settings, p("translation"), 30)
    assert calls == ["ccc"]
    seal = cache.verify(tmp_path, "translation")
    trans = cache.Targets(tmp_path, expected_sha256=seal)
    assert np.array_equal(trans["t/0"], trans["t/3"])
    assert not np.array_equal(trans["t/0"], trans["t/1"])
    with pytest.raises(ValueError, match="base translation"):
        cache.encode(tmp_path, "gloss", settings, p("gloss"), 30, "unbound")
    calls.clear()
    cache.encode(tmp_path, "gloss", settings, p("gloss"), 30, seal)
    assert calls == ["dddd"]
    g = cache.Targets(
        tmp_path, "gloss", expected_sha256=cache.verify(tmp_path, "gloss")
    )
    assert np.array_equal(g["g/0"], trans["t/1"])
    assert np.isclose(np.linalg.norm(g["g/1"]), 1)
    shard = tmp_path / "translation/shards/0000000/vectors.npy"
    shard.write_bytes(shard.read_bytes() + b"x")
    with pytest.raises(ValueError, match="digest"):
        cache.verify(tmp_path, "gloss")


def test_normalization_rejects_missing_shapes_and_zero_vectors():
    with pytest.raises(ValueError):
        cache.normalize([[1, 2, 3]])
    with pytest.raises(ValueError):
        cache.normalize(np.zeros((1, 1024)))
    with pytest.raises(ValueError):
        cache.normalize(np.full((1, 1024), np.nan))
