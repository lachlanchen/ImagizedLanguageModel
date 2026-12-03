from collections import Counter
from hashlib import sha256
import pickle
import numpy as np
import pytest
from ilm.visual_lm import kaikki_lexical as lex


def tile(k):
    return sha256(bytes([k]) * 1024).hexdigest()


def vocab(keys):
    return lex.Vocabulary(
        Counter({k: 3 for k in keys}), Counter({k: 5 for k in keys}), 3
    )


def test_sparse_fit_equals_enumerated_em():
    src = vocab([b"Ca", b"Cb", b"Cc"])
    trg = vocab([b"Wp", b"Wq", b"Wr"])
    x = [
        src.encode({b"Ca": 2, b"Cb": 1}),
        src.encode({b"Cb": 1}),
        src.encode({b"Ca": 3}),
    ]
    y = [
        trg.encode({b"Wp": 1, b"Wq": 1}),
        trg.encode({b"Wp": 2}),
        trg.encode({b"Wq": 1}),
    ]
    table = lex.Alignment.fit(x, y, src, trg)
    law = np.tile(trg.background, (3, 1))
    for _ in range(5):
        counts = np.zeros_like(law)
        for q, a in zip(x, y, strict=True):
            for j, v in zip(a.ids, a.counts, strict=True):
                atom = np.array(
                    [0.8 * w * law[i, j] for i, w in zip(q.ids, q.mix, strict=True)]
                )
                den = 0.2 * trg.background[j] + atom.sum()
                for i, m in zip(q.ids, atom, strict=True):
                    counts[i, j] += v * m / den
        law = (counts + 2 * trg.background) / (counts.sum(axis=1)[:, None] + 2)
    np.testing.assert_allclose(
        table.excess.toarray() + table.backoff[:, None] * trg.background,
        law,
        atol=1e-14,
    )
    for q in x:
        expected = 0.2 * trg.background + 0.8 * sum(
            w * law[i] for i, w in zip(q.ids, q.mix, strict=True)
        )
        np.testing.assert_allclose(table.predict(q, trg), expected)
    d = np.array([0.2, 0.7, 0.1])
    np.testing.assert_allclose(
        table.propagate(d, trg), 0.2 * trg.background + 0.8 * d @ law
    )


def test_physical_features_and_unknowns():
    a, b, c, d = map(tile, range(1, 5))
    w = lex.WHITE
    words = lex.features([w, a, b, c, d, w, w, a, b, c, d, w], False)
    assert sorted(words.values()) == [0.5, 0.5, 2.0]
    chinese = lex.features([a, b, w, c, w], True)
    assert sorted(chinese.values()) == [0.5, 1, 1, 1]
    with pytest.raises(ValueError):
        lex.features(["decoded-word"], True)
    v = lex.Vocabulary(
        Counter({b"Ca": 1, b"Bz": 1}), Counter({b"Ca": 1, b"Bz": 0.5}), 1
    )
    vec = v.encode({b"Ca": 1, b"Coov": 2, b"Bz": 0.5})
    assert list(vec.ids) == [0, 1]
    assert lex.lift(v.background, vec, v) == 0.0


@pytest.mark.parametrize("translated", [False, True])
def test_choice_is_single_example_and_survives_reload(tmp_path, translated):
    one, two, shared, third, p, q, u, v = map(tile, range(1, 9))
    cases = []
    for i in range(8):
        first = i % 2 == 0
        cases.append(
            dict(
                id=str(i),
                example=(shared, one if first else two, third),
                gloss=(p if first else q,),
                translation=(u if first else v,) if translated else None,
            )
        )
    m, stats = lex.Baseline.fit(cases)
    assert len(m.tables) == (3 if translated else 1)
    assert stats["rows"] == 8
    opts = [(p,), (q,)]
    assert m.choose(cases[0]["example"], opts) == 0
    assert m.choose(cases[1]["example"], opts) == 1
    assert m.choose(cases[0]["example"], opts[::-1]) == 1
    assert m.choose((tile(42),), [(tile(43),)] * 2) == 0
    path = tmp_path / "checkpoint.pkl"
    path.write_bytes(pickle.dumps(m))
    assert m.scores(cases[0]["example"], opts) == lex.Baseline.load(path).scores(
        cases[0]["example"], opts
    )
    if translated:
        tr = m.tables["translation"][0].predict(
            m.chinese.encode(lex.features((shared, two), True)), m.english
        )
        pg = m.tables["pivot"][0].propagate(tr, m.english)
        assert np.isclose(pg.sum(), 1.0) and np.all(pg > 0)
