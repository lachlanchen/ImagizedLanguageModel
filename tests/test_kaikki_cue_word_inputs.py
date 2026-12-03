from collections import Counter
from hashlib import sha256

from scripts.etym import kaikki_cue_words, prepare_kaikki_chinese_senses as data
from scripts.etym.prepare_word_plan_inputs import project


def test_sealed_train_fields_and_cue_slices():
    bank = kaikki_cue_words.load()
    assert (len(bank.links), len(bank.pairs)) == (968, 2090)
    assert all(sha256(raw).hexdigest() == k for k, raw in bank.palette.items())
    seen = set()
    for r in data.train():
        if r["id"] in bank.links:
            link = bank.links[r["id"]]
            assert all(
                getattr(link, k) == r[k]
                for k in ("head", "example", "gloss", "translation")
            )
            seen.add(r["id"])
    assert seen == set(bank.links)
    words = set()
    n = Counter()
    for left, right in bank.pairs:
        a, b = bank.links[left.row_id], bank.links[right.row_id]
        assert a.head == b.head and a.example != b.example and a.gloss != b.gloss
        for link, side in ((a, left), (b, right)):
            n[len(side.cues)] += 1
            for cue in side.cues:
                words.add(cue.word)
                for field in ("gloss", "translation"):
                    for start, end in getattr(cue, field):
                        actual = getattr(link, field)[start:end]
                        assert len(actual) == len(cue.word)
                        assert all(k in bank.palette for k in actual)
    assert n == {1: 4128, 2: 52} and len(words) == 313


def test_projection_allowlists_prior_and_ignores_every_other_answer_field():
    prior = {"png": "z", "length": 1, "stop": "eos"}
    row = {
        "id": "h",
        "head": "a",
        "candidates": ["secret"],
        "examples": [
            {
                "id": "e",
                "png": "b",
                "choices": {"first": 0},
                "scores": (0, 1),
                "free": {
                    "conditioned": {**prior, "extra": "hidden"},
                    "head_only": {"png": "secret"},
                },
            }
        ],
    }
    assert project([row]) == [
        {"id": "h", "head": "a", "examples": [{"id": "e", "png": "b", "prior": prior}]}
    ]
