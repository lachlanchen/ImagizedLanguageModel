import itertools
import math

import numpy as np
import pytest

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm import masked_count_definition as closed
from ilm.indexed_count_canvas import IndexedModel
from ilm.open_count_canvas import ESCAPE, Model, Spelling
from scripts.write_open_count_definition import query


def fitted():
    trainer = closed.Trainer()
    page = ink.source("sunny", "sun", "-y", "sun bright bright")
    for text in ["bright sun", "a bright", "sun bright", "sun bright"]:
        trainer.observe(native.Page.read(page), native.target_words(ink.answer(text)))
    # Here sun and bright are literal actions. On the queried page each is
    # also named by a copy action, including two source positions for bright.
    other = ink.source("stony", "stone", "-y", "hard")
    trainer.observe(
        native.Page.read(other), native.target_words(ink.answer("sun bright"))
    )
    return Model(IndexedModel(trainer.state()), Spelling([2] * 94, 47)), page


def test_length_one_and_two_mass_plus_analytic_tail():
    model, png = fitted()
    session = model.session(png)
    law = session.posterior([None, None], 0)
    finite = session.closed.surfaces
    # Enumerate every native singleton and every two-glyph word. All other
    # closed mass is finite; the remaining spelling mass is the geometric tail.
    mass = math.fsum(
        2 ** law.log2prob(bytes(x))
        for n in (1, 2)
        for x in itertools.product(range(94), repeat=n)
    )
    closed_tail = sum(p for w, p in zip(finite, law.closed) if len(w) > 2)
    tail = (1 - ESCAPE) * closed_tail + ESCAPE * (1 - model.spelling.end) ** 2
    assert mass + tail == pytest.approx(1.0, abs=1e-13)
    for word in (native.key("sun"), native.key("bright")):
        assert word in model.closed.literals and word in session.closed.copies
        i = session.closed.index[word]
        expected = (1 - ESCAPE) * law.closed[i] + ESCAPE * 2 ** model.spelling.log2prob(
            word
        )
        assert 2 ** law.log2prob(word) == pytest.approx(expected, rel=1e-14)


def test_new_singleton_can_win_over_all_trained_and_copy_words():
    trainer = closed.Trainer()
    png = ink.source("head", "base", "-y", "hint")
    page = native.Page.read(png)
    for i in range(256):
        trainer.observe(page, [bytes([i // 94, i % 94])])
    model = Model(IndexedModel(trainer.state()), Spelling([100000] + [0] * 93, 100000))
    session = model.session(png)
    law = session.select([None], "infill")[1]
    best = bytes([0])
    assert best not in session.closed.index
    assert law.mode() == (best, pytest.approx(2 ** law.log2prob(best)))
    assert all(law.log2prob(best) > law.log2prob(w) for w in session.closed.surfaces)
    assert native.target_words(model.predict(png)["png"]) == (best,)


@pytest.mark.parametrize("mode", closed.MODES)
def test_visible_clamping_long_unknown_and_exact_draw(mode):
    model, png = fitted()
    words = (bytes([93]) * 1703, native.key("unseen"))
    session = model.session(png)
    canvas = [None, None]
    bits = -math.log2(session.lengths()[1])
    for _ in canvas:
        j, law = session.select(canvas, mode)
        blank = [i for i, w in enumerate(canvas) if w is None]
        if mode == "infill":
            assert j == max(blank, key=lambda i: session.posterior(canvas, i).mode()[1])
        assert session.closed.action(words[j]) == closed.UNKNOWN
        assert law.log2prob(words[j]) == pytest.approx(
            math.log2(ESCAPE) + model.spelling.log2prob(words[j])
        )
        bits -= law.log2prob(words[j])
        canvas[j] = words[j]
    assert 10000 < bits == pytest.approx(model.score(png, words, mode))
    assert math.isinf(model.score(png, words[:1], mode))
    assert model.sample(png, mode, 151) == model.sample(png, mode, 151)
    for record in (model.predict(png, mode), model.sample(png, mode, 151)):
        output_words = native.target_words(record["png"])
        bits = -math.log2(record["length_probability"])
        for step in record["trace"]:
            assert bytes.fromhex(step["key"]) == output_words[step["position"]]
            bits -= math.log2(step["probability"])
        assert bits == pytest.approx(model.score(png, output_words, mode))
    assert math.isfinite(
        query(model, png, mode, words[0], '[null,"unknown"]', 0)["log2_probability"]
    )


def test_sampler_reaches_open_branch_and_rejects_illegal_glyphs():
    model, png = fitted()
    law = model.session(png).posterior([None, None], 0)
    seed = next(i for i in range(2000) if np.random.default_rng(i).random() < ESCAPE)
    direct = np.random.default_rng(seed)
    direct.random()
    w = model.spelling.sample(direct)
    assert law.sample(np.random.default_rng(seed)) == w
    assert w not in law.session.closed.index
    for bad in [b"", bytes([94]), bytes([255])]:
        with pytest.raises(ValueError):
            law.log2prob(bad)


def test_native_ties_and_unseen_singleton_inside_closed_support():
    trainer = closed.Trainer()
    png = ink.source("head", "base", "-y", "x")
    page = native.Page.read(png)
    for k in [1, 0]:
        trainer.observe(page, [bytes([k])])
    model = Model(IndexedModel(trainer.state()), Spelling([1] * 94, 94))
    session = model.session(png)
    law = session.posterior([None], 0)
    assert law.log2prob(bytes([0])) == law.log2prob(bytes([1]))
    assert law.mode()[0] == model.spelling.best == bytes([0])
    assert law.mode()[1] == pytest.approx(2 ** law.log2prob(bytes([0])))
