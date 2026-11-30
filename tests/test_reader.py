"""The count reader as a tool: probabilities, saving, writing and the page-image loop."""

import numpy as np

from ilm.reader import Reader, vocabulary

TEXT = ("the cat sat on the mat and the dog sat on the log. " * 40 + "a bird sang in the tree while the cat slept on the mat. " * 30) * 3


def small():
    vocab = vocabulary(TEXT)
    index = {c: i for i, c in enumerate(vocab)}
    ids = np.array([index[c] for c in TEXT], np.int64)
    return Reader.build(ids[:-600], vocab, ids[-600:], log=lambda *_: None)


def test_distribution_is_normalised_and_prefers_the_copied_continuation():
    r = small()
    p = r.next_distribution(r.encode("the cat sat on the ma"))
    assert abs(p.sum() - 1) < 1e-9 and (p >= 0).all()
    assert r.vocab[int(p.argmax())] == "t"


def test_save_and_load_give_the_same_reader(tmp_path):
    r = small()
    r.save(tmp_path / "m")
    q = Reader.load(tmp_path / "m")
    h = r.encode("a bird sang in the tr")
    assert np.allclose(r.next_distribution(h), q.next_distribution(h))
    assert abs(r.score(TEXT[:1300])["bits_per_character"] - q.score(TEXT[:1300])["bits_per_character"]) < 1e-9


def test_a_page_image_is_read_back_exactly(tmp_path):
    r = small()
    text = "the dog sat on the mat"
    r.page(text, tmp_path / "page.png", cols=8)
    assert r.read_page(tmp_path / "page.png") == text


def test_writing_never_repeats_a_run_of_four():
    r = small()
    out = r.write("the cat ", 80, temperature=0.7, seed=3)
    runs = [out[i : i + 4] for i in range(len(out) - 3)]
    assert len(out) == 80 and len(runs) == len(set(runs))
