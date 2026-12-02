"""Check reuse of a suffix edit on a genuinely unseen ink cell and persistence of the predictor."""

from ilm.visual_lm.word_derivation import WordDerivation, derive, picture, surface


def test_edit_transports_unseen_ink_through_save_reload(tmp_path):
    a, b, c, suffix, key = ((bytes([i]) * 1024,) for i in (8, 23, 44, 78, 199))
    model = WordDerivation()
    for head in (a + suffix, b + suffix):
        model.observe(key, head, head[:-1])
    model.index()
    original = model.answer(picture(c + suffix), picture(key))
    assert surface(original) == c
    weights = tmp_path / "programs.json.gz"
    model.save(weights)
    restored = WordDerivation.load(weights)
    assert surface(restored.answer(picture(c + suffix), picture(key))) == c
    assert restored.predict(c + suffix, key, "nearest") in (a, b)


def test_edit_requires_compatible_source_edges_and_nonempty_middle():
    a, b, c = ((bytes([i]) * 1024,) for i in (8, 23, 44))
    # Reuse the preserved middle on either side of the learned edge replacement.
    rule, *_ = derive(a + b, b + c)
    assert rule.apply(a + b) == b + c
    assert rule.apply(a + b + b) == b + b + c
    assert rule.apply(a) is None
    assert rule.apply(c + b) is None
