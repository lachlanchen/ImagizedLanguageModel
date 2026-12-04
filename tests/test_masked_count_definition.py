import itertools
import math

import pytest

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm import masked_count_definition as masked


def fitted():
    trainer = masked.Trainer()
    raw = ink.source("testy", "test", "-y", "this this")
    page = native.Page.read(raw)
    for phrase in ("this test", "a test", "the test", "a testy", "a test"):
        trainer.observe(page, native.target_words(ink.answer(phrase)))
    return masked.Model(trainer.state()), raw


@pytest.mark.parametrize("mode", masked.MODES)
def test_exact_length_conditioned_law_and_output(mode):
    model, raw = fitted()
    session = model.session(raw)
    assert session.lengths().sum() == pytest.approx(1.0)
    total = sum(2**(-model.score(raw, pair, mode)) for pair in itertools.product(session.surfaces,repeat=2))
    assert total == pytest.approx(1.0, abs=1e-12)
    answer = model.predict(raw,mode)
    words = native.target_words(answer["png"])
    assert answer["length"] == len(words) == answer["planned_length"] == 2
    assert answer["stop"] == "length_complete"
    assert sorted(t["position"] for t in answer["trace"]) == [0,1]
    for t in answer["trace"]:
        assert words[t["position"]].hex() == t["key"]
    bits = -sum(math.log2(t["probability"]) for t in answer["trace"])
    assert model.score(raw,words,mode) == pytest.approx(bits)
    assert model.score(raw,(native.key("unseen"),)*2,mode) == math.inf
    assert model.score(raw,(native.key("test"),),mode) == math.inf


def test_aliases_invalid_copies_and_observed_neighbours():
    trainer = masked.Trainer()
    raw = ink.source("sunny","sun","-y","sun sun bright")
    trainer.observe(native.Page.read(raw),native.target_words(ink.answer("sun bright")))
    trainer.observe(native.Page.read(ink.source("stony","stone","-y","hard")),
                    native.target_words(ink.answer("sun stone")))
    model = masked.Model(trainer.state())
    for page in (raw, ink.source("silky","silk","-y","sun")):
        session = model.session(page)
        for j, canvas in ((0,[None,None]), (0,[None,native.key("sun")]), (1,[native.key("sun"),None])):
            post = session.posterior(canvas,j)
            assert post.sum() == pytest.approx(1)
            assert min(post) >= 0
    assert masked.copy_actions(native.Page.read(raw))[native.key("sun")] == masked.BASE


def test_confident_right_slot_can_be_committed_first():
    model, raw = fitted()
    session = model.session(raw)
    canvas = [None,None]
    assert session.select(canvas,"infill")[0] == 1
    assert session.select(canvas,"left")[0] == 0
    with pytest.raises(ValueError):
        session.select(canvas,"unregistered")


def test_seeded_surface_draw_and_raster_reveal():
    from PIL import Image
    from io import BytesIO
    from scripts.sample_count_canvas import frames, sample

    model, raw = fitted()
    result = sample(model,raw,"infill",427)
    assert result == sample(model,raw,"infill",427)
    images = list(frames(result["png"],result["trace"]))
    assert len(images) == result["length"]+1
    assert images[-1] == result["png"]
    assert Image.open(BytesIO(images[0])).getextrema() == (255,255)
    assert model.score(raw,native.target_words(result["png"]),"infill") == pytest.approx(result["bits"])
