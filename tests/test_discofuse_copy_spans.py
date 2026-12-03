import itertools

from scripts.census_discofuse_copy_spans import first_cut, opening, possible_multi


def test_plain_punctuation_and_censored_first_are_disjoint():
    words = [(0,), (1,), (2,), (3,), (4,), (5,), (2, 0), (2, 5)]
    src = [1, 3, 2, 4, 4]
    assert first_cut(src, [1, 3, 2, 0], words, 0, {0, 5}) == ("plain", 3)
    for first in ([1, 3, 2], [1, 3, 6], [1, 3, 2, 5]):
        assert first_cut(src, first, words, 0, {0, 5}) == ("punctuation", 3)
    assert first_cut([1, 7, 4], [1, 6], words, 0, {0, 5}) == ("punctuation", 2)
    assert first_cut(src, [1, 3, 2, 1, 0], words, 0, {0, 5}) == ("partial", 3)
    assert first_cut(src, [1, 2, 2, 0], words, 0, {0, 5}) == ("none", None)


def test_earlier_opening_and_censor_at_departure():
    s = [1, 2, 3, 4, 5, 6, 7]
    assert opening(s, [1, 2, 5, 6, 7], 3) == (4, 2, 2, 0)
    assert opening(s, [1, 9, 5, 6, 7], 3) == (4, 2, 1, 0)
    assert opening(s, [3, 4, 5, 6, 7], 2) == (2, 0, 0, 0)


def test_alternative_resumes_match_explicit_surface_enumeration():
    for s in itertools.product(range(2), repeat=5):
        for g in itertools.product(range(2), repeat=4):
            for c in range(1, len(s)):
                r, k, _, _ = opening(s, g, c)
                for threshold in (1, 3):
                    outputs = {s[b:e] + s[j:] for j in range(c, len(s)-threshold+1)
                               for e in range(2, j+1) for b in range(e-1)}
                    assert (r < len(s) and possible_multi(s, g, k, threshold)) == (g in outputs)
