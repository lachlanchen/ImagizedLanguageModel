from ilm.visual_lm.coordination_endpoint import (
    CoordinationEndpointWriter,
    Word,
    supervision,
)


def test_alignment_distinguishes_longest_suffix_and_construction():
    source = (1, 2, 3, 4, 5, 6)
    gold = ((1, 2, 3, 0), (1, 2, 5, 6))
    assert supervision(source, *gold, 0, "SINGLE_VP_COORD") == (3, 4, 2)
    assert supervision(source, *gold, 0, "SINGLE_S_COORD") is None
    assert supervision(source, gold[0], (2, 5, 6), 0, "SINGLE_VP_COORD") is None


def test_source_only_endpoint_and_control_save_reload(tmp_path):
    # Two-glyph words are distinct native images, including an unseen replacement.
    def ink(i):
        return bytes([i]) * 2048

    good = (1, 2, 3, 4, 5, 6)
    neg = (7, 8, 9, 4, 10, 11)

    def encode(seq):
        return tuple(Word.read(ink(i)) for i in seq)

    examples = [(encode(good), (3, 4, 2)), (encode(neg), None)] * 12
    w = CoordinationEndpointWriter.fit(examples, ink(12))
    path = tmp_path / "model.pkl"
    w.save(path)
    w = CoordinationEndpointWriter.load(path)
    src = tuple(map(ink, good))
    assert w.plan(src) == (3, 4, 2) and w.plan(tuple(map(ink, neg))) is None
    fallback = (src,)
    assert w.realize(src, None, fallback) is fallback
    assert w.realize(src, w.plan(src), fallback) == (
        src[:3] + (ink(12),),
        src[:2] + src[4:],
    )
    assert w.realize(src, w.plan(src), fallback, one_word=True)[1] == src[:1] + src[4:]
