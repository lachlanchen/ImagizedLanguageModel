from itertools import product
from rapidfuzz.distance import Levenshtein
from ilm.tla_dictionary_reader import DictionaryReader, label_permutation


def reader():
    pairs = [("aa", "x"), ("bb", "x"), ("ab", "z"), ("ab", "y"), ("aba", "z")]
    return DictionaryReader(
        None,
        [dict(keys=list(form), entry={"lemma_id": label}) for form, label in pairs],
    )


def test_all_positive_radius_ties_and_exact_homographs():
    r = reader()
    for n in range(1, 5):
        for query in product("abc", repeat=n):
            distances = [Levenshtein.distance(query, f) for f in r.surface_forms]
            for limit in range(5):
                d = min(distances)
                assert r.lookup(query, limit) == (
                    (d, tuple(i for i, v in enumerate(distances) if v == d))
                    if d < limit
                    else (None, ())
                )
    d, inds = r.lookup(("a", "b"), 1)
    assert d == 0 and r.form_lemmas[inds[0]] == ("y", "z")


def test_renaming_is_bijective_without_fixed_points():
    remap = label_permutation(["1", "2", "3", "1"])
    assert set(remap) == set(remap.values()) and all(k != v for k, v in remap.items())
