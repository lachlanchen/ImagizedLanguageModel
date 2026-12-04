import gzip
import json
import math

import pytest

from ilm import definition_count as count
from ilm import derivative_ink as ink


def fitted():
    page = count.Page.read(ink.source("cloudy", "cloud", "-y", "wet wet sky"))
    trainer = count.Trainer()
    for text in ("wet wet sky", "cloud sky", "a cloud"):
        trainer.observe(page, count.target_words(ink.answer(text)))
    state = json.loads(gzip.decompress(trainer.pack("ordered")))
    tables = {(bytes.fromhex(a),tuple(h)):dict(v) for a,h,v in state["tables"]}
    model = count.Model("ordered",[bytes.fromhex(w) for w in state["words"]],state["glyph_counts"],
                        state["token_count"],tables)
    return model, page


def test_image_addresses_and_repeated_copy():
    model, page = fitted()
    roles = count.Roles(page, "ordered")
    wet = count.key("wet")
    state = roles.advance(count.START, wet, model.vocabulary)
    assert state[0][-1] == count.FIRST_SLOT and state[1] == 0
    assert set(roles.aliases(wet, state[1], model.vocabulary)) == {
        model.vocabulary[wet], count.NEXT, count.FIRST_SLOT, count.FIRST_SLOT - 1}
    assert roles.advance(state, wet, model.vocabulary) == ((count.FIRST_SLOT, count.NEXT), 1)


def test_known_mass_plus_unbounded_escape_tail_and_mode():
    model, page = fitted()
    for query in (page, count.Page.read(ink.source("kindly","kind","-ly","nice"))):
        roles = count.Roles(query, "ordered")
        support = {*model.words, roles.head, roles.base, *roles.gloss, model.best_glyph}
        for state in (count.START, roles.advance(count.START, roles.base, model.vocabulary)):
            probs = {w:2**model.score_word(roles,state,w) for w in [None,*support]}
            tail = count.ESCAPE * (1 - sum(2**model.open_log(w) for w in support))
            assert sum(probs.values()) + tail == pytest.approx(1)
            selected = model.choose(roles,state)
            assert probs[selected] == pytest.approx(max(probs.values()))
            assert math.isfinite(model.score_word(roles,state,count.key("z"*1000)))


def test_native_render_and_score_whole_target_with_stop():
    model, page = fitted()
    result = model.generate(page)
    assert ink.read_answer(result["png"]) == result["text"]
    words = count.target_words(ink.answer("wet wet sky"))
    state, bits = count.START, 0
    roles = count.Roles(page, "ordered")
    for w in words:
        bits -= model.score_word(roles,state,w)
        state = roles.advance(state,w,model.vocabulary)
    assert model.score(page, words) == pytest.approx(bits-model.score_word(roles,state,None))
