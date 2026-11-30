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


def copying():
    vocab = vocabulary(TEXT)
    index = {c: i for i, c in enumerate(vocab)}
    ids = np.array([index[c] for c in TEXT], np.int64)
    return Reader.build(ids[:-600], vocab, ids[-600:], copy=True, log=lambda *_: None)


def test_copy_memory_never_scores_worse_on_development_text_and_survives_saving(tmp_path):
    r = copying()
    assert r.info["development_bits_with_copy"] <= r.info["development_bits"] + 1e-9
    p = r.next_distribution(r.encode("while the cat slept on the ma"))
    assert abs(p.sum() - 1) < 1e-9 and r.vocab[int(p.argmax())] == "t"
    r.save(tmp_path / "m")
    q = Reader.load(tmp_path / "m")
    assert (q.text == r.text).all()
    assert np.allclose(p, q.next_distribution(q.encode("while the cat slept on the ma")))
    assert abs(r.score(TEXT[:1300])["bits_per_character"] - q.score(TEXT[:1300])["bits_per_character"]) < 1e-9
    assert (tmp_path / "m" / "suffix_cache.npy").exists()


def test_one_step_and_batch_scoring_agree_with_the_copy_memory():
    r = copying()
    ids = r.encode(TEXT[300:300 + 129])
    batch = r.score(TEXT[300:300 + 129])["bits_per_character"]
    step = []
    for w in range(2):
        for j in range(1, 65):
            h = ids[w * 64 : w * 64 + j]
            step.append(-np.log2(r.next_distribution(h)[ids[w * 64 + j]]))
    assert abs(np.mean(step) - batch) < 1e-6


def test_writing_does_not_recite_the_training_text():
    r = copying()
    out = r.write("the cat sat ", 60, temperature=0.7, seed=5, no_repeat=0, max_copy=6)
    ids, mem = r.encode("the cat sat " + out), r.suffix()
    for i in range(12 + 7, len(ids) + 1):  # every run of 7 that ends in the written part
        assert mem.propose(ids[i - 7 : i][::-1], 7)[0] == 0
