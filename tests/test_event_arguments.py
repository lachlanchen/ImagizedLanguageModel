"""Constructed native ink only. Integers below stand for distinct 32×32 tiles."""

import numpy as np
import pytest

from ilm.visual_lm import event_arguments as ea
from ilm.visual_lm.event_arguments import ArgumentReader


def ink(*tiles):
    return b"".join(tile.to_bytes(1024, "big") for tile in tiles)


PASSIVE, ACTIVE, BY, AND, ADVERB, FIRST, SECOND, END = map(ink, range(1, 9))


def patterns(s, o):
    # Parallel layouts differ in the auxiliary or the words beside the second verb.
    yield (s, ACTIVE, SECOND, END), 2, 0, 4
    yield (s, PASSIVE, SECOND, END), 2, 4, 0
    yield (s, PASSIVE, SECOND, BY, o, END), 2, 4, 0
    yield (s, FIRST, o, AND, ADVERB, SECOND, END), 1, 0, 2
    yield (s, FIRST, o, AND, ADVERB, SECOND, END), 5, 0, 7
    yield (s, FIRST, o, AND, o, SECOND, END), 5, 4, 7
    yield (ADVERB, SECOND, END), 1, 3, 3


def training():
    for i in range(48):
        yield from patterns(ink(100 + i, 70, 71), ink(200 + i, 70, 71))


@pytest.fixture(scope="module")
def readers():
    return [ArgumentReader.fit(training(), geometry=control) for control in (False, True)]


def test_auxiliaries_shared_subject_and_missing_arguments(readers):
    reader = readers[0]
    for words, p, actor, undergoer in patterns(ink(451, 70, 71), ink(452, 70, 71)):
        distributions = reader.predict(words, p)
        assert tuple(v.argmax() for v in distributions) == (actor, undergoer)
        for v in distributions:
            assert isinstance(v, np.ndarray) and v.shape == (len(words) + 1,)
            assert np.isfinite(v).all() and (v > 0).all()
            assert v.sum() == pytest.approx(1.0)


def test_geometry_is_blind_to_auxiliary_and_other_ink(readers):
    reader = readers[1]
    a, b = list(patterns(ink(100), ink(200)))[:2]
    for other in (b[0], (ink(999),) * len(a[0])):
        for left, right in zip(reader.predict(a[0], a[1]), reader.predict(other, b[1])):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("arm", [0, 1])
def test_exact_restoration_and_overwrite(readers, arm, tmp_path):
    path = tmp_path / "nested" / "reader.pkl"
    readers[1 - arm].save(path)
    readers[arm].save(path)
    restored = ArgumentReader.load(path)
    for words, p, *_ in patterns(ink(400, 70, 71), ink(500, 71)):
        for before, after in zip(readers[arm].predict(words, p), restored.predict(words, p)):
            np.testing.assert_array_equal(before, after)


def test_missing_word_backs_off_through_optical_endings(readers):
    optics = readers[0]._optics
    keys = ea._ink([ink(500, 70, 71), ink(500, 71), ink(500)])
    actual, categories = optics.page(keys)
    _, ending, cell, pooled = optics.rates
    np.testing.assert_array_equal(actual[0], ending[optics.lexicon.ending[keys[0][1]]])
    np.testing.assert_array_equal(actual[1], cell[optics.lexicon.last[keys[1][2]]])
    np.testing.assert_array_equal(actual[2], pooled)
    assert np.all(categories[:, 0] == 0)


def test_sentence_fold_excludes_every_predicate_and_counts_repeated_words():
    w = (ink(20), FIRST, ink(20), AND, SECOND)
    rows = [(w, 1, 0, 2), (w, 4, 0, len(w))]
    data, lexicon, endings, last = ea._read(iter(rows), False)
    assert data[0].fold == data[1].fold
    counts = ea._count_events(data, len(lexicon.whole)).sum(axis=0)
    nominal = counts[data[0].words[0]]
    assert (nominal[0], nominal[2], nominal[5]) == (4, 2, 1)
    assert counts[data[0].words[3], 8] == 1
    _, crossfit, _ = ea._fit_optics(data, lexicon, endings, last)
    assert np.all(crossfit[data[0].fold] == 0)


def test_negative_sampling_keeps_all_labels_and_counts_the_complement():
    row = ea._Row(range(20), 10, 4, 15, 0)
    choices, weights = ea._sample(row, np.random.default_rng(9))
    assert len(set(choices)) == len(choices) == 8
    assert weights.sum() == pytest.approx(21)
    for position in (20, 4, 15):
        assert weights[choices == position].tolist() == [1]


@pytest.mark.parametrize("words,p", [
    (["token"], 0), ([("token", "NOUN")], 0), ([17], 0),
    ([b"short"], 0), ([bytes(1024)], 0), ([ink(1) + bytes(1024)], 0),
    ([], 0), ([FIRST], -1), ([FIRST], 1), ([FIRST], 0.5), ([FIRST], True),
])
def test_input_boundary_in_both_arms(readers, words, p):
    for reader in readers:
        with pytest.raises((TypeError, ValueError)):
            reader.predict(words, p)


@pytest.mark.parametrize("rows", [[], [((FIRST,), 0, -1, 1)], [((FIRST,), 0, 1, 2)]])
def test_invalid_training_rows(rows):
    with pytest.raises(ValueError):
        ArgumentReader.fit(iter(rows))
