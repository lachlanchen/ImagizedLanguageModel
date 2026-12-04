from itertools import product

from rapidfuzz.distance import Levenshtein

from ilm.tla_dictionary_lookup import DictionaryLookup, unanimous_lemma


def exhaustive(forms, q, d):
    distances = [Levenshtein.distance(q, f) for f in forms]
    best = min(distances, default=d)
    if best >= d:
        return None, ()
    return best, tuple(i for i, v in enumerate(distances) if v == best)


def test_threshold_and_every_native_tie_against_full_edit_distance():
    # Includes repeated signs, the empty spelling, duplicate bank addresses,
    # and an unseen sign which occurs more than once in some query strings.
    forms = [f for n in range(5) for f in product("ab", repeat=n)] + [("b",)]
    lookup = DictionaryLookup(forms)
    for n in range(5):
        for q in product("abc", repeat=n):
            for d in range(6):
                assert lookup.lookup(q, d) == exhaustive(forms, q, d)
    assert DictionaryLookup([]).lookup(("?",), 4) == (None, ())


def test_radius_one_move_is_false_positive_and_consensus_uses_all_ties():
    # ab -> ba shares a deletion signature but costs two edits.
    r = DictionaryLookup([tuple("ba"), tuple("aa"), tuple("bb")])
    assert r.query(tuple("ab"), 2).distance_evaluations == 3
    assert r.lookup(tuple("ab"), 2) == (1, (1, 2))
    assert r.lookup(tuple("ab"), 1) == (None, ())
    assert unanimous_lemma((1, 2), [("old",), ("new",), ("new",)]) == "new"
    assert unanimous_lemma((1, 2), [("old",), ("new", "old"), ("new",)]) is None
    assert unanimous_lemma((), []) is None


def test_zero_overlap_still_beats_fit_and_exact_form_keeps_all_addresses():
    r = DictionaryLookup([tuple("aaa"), tuple("bb"), tuple("aaa")])
    assert r.lookup(tuple("cc"), 3) == (2, (1,))
    assert r.lookup(tuple("aa"), 3) == (1, (0, 2))
    assert r.lookup(tuple("aaa"), 1) == (0, (0, 2))


def test_two_distinct_dictionary_tie_decisions_on_native_images():
    """Replay actual multi-form conflicts and agreement with their edition witnesses."""
    from copy import copy

    import pytest

    from scripts.replay_tla_dictionary_lookup import DIRECTORY, FIT_SHA, DictionaryReader, data, form_key

    if not (DIRECTORY / "fit.json").exists():
        pytest.skip("requires the pooled dictionary and its frozen FIT reader")
    assert data.file_hash(DIRECTORY / "fit.json") == FIT_SHA
    dense = DictionaryReader.load(DIRECTORY)
    indexed = copy(dense)
    indexed.lookup = DictionaryLookup.from_reader(dense).lookup
    fixtures = [
        (111, 0, "275c6d531af8b31f286d3b1c94b49a06343daa3da95bf2f2828c3a3d46fb10a3",
         2, [111, 1326, 5160], ["133240", "83540", "851818"], 5),
        (165, 7, "99c842f86eb9e53432a802865e4beb43f54be5601972fe8f93057d68a16e988d",
         4, [165, 166], ["175260"], 2),
    ]
    for address, drop, digest, threshold, tied, labels, entry_count in fixtures:
        source = data.read(dense.dictionary_png(address))[0]
        keys = source[:drop] + source[drop + 1 :]
        assert form_key(keys) == digest
        png = data.pack((keys,), dense.palette)
        assert data.read(png) == (keys,)
        expected = exhaustive(dense.surface_forms, keys, threshold)
        assert expected == (1, tuple(tied))
        full = dense.predict(png)
        assert indexed.predict(png) == full
        word, = full["words"]
        assert not word["known"] and word["train_distance"] == threshold
        assert word["dictionary_distance"] == 1 and word["witness_indices"] == tied
        witnesses = [e for i in tied for e in dense.entries[i]]
        assert len(witnesses) == entry_count
        assert sorted({e["lemma_id"] for e in witnesses}) == labels == word["tied_lemmas"]
        assert word["full"] == (labels[0] if len(labels) == 1 else word["baseline"])
