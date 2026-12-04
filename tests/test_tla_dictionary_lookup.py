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
