from collections import Counter

from scripts.audit_opening_choice_actions import count_page


def census(source, left, right, bank):
    counts, multiplicities, half_votes = Counter(), Counter(), Counter()
    opening = count_page(tuple(source.split()), tuple(left.split()), tuple(right.split()), ".",
                         bank, counts, multiplicities, half_votes)
    return opening, counts, multiplicities, half_votes


def test_two_copy_offsets_and_bank_alias():
    opening, c, hist, votes = census("A A X who left .", "A .", "A who left .", {("A",): 7})
    assert opening == ("A",)
    assert hist == Counter({("both", 2): 1})
    assert votes == Counter({7: 1})
    assert c["matching_copy_addresses"] == 2


def test_empty_is_one_action_even_when_many_offsets_exist():
    opening, c, hist, votes = census("A X who left .", "A .", "who left .", {})
    assert opening == ()
    assert hist == Counter({("empty", 0): 1}) and not votes
    assert c["previous_selection_nonempty_copy"] == 0


def test_shorter_bank_resume_does_not_license_canonical_opening():
    opening, c, hist, votes = census("A X and they left .", "A .", "He and they left .", {("He", "and"): 1})
    assert opening == ("He",)
    assert hist == Counter({("neither", 0): 1}) and not votes
    assert c["bank_only_at_shorter_sufficient_suffix"] == 1


def test_illegal_later_span_is_excluded():
    opening, c, hist, votes = census("A X who left .", "A .", "who who left .", {("who",): 1})
    assert opening == ("who",)
    assert c["span_occurs_only_outside_legal_prefix"] == 1
    assert hist == Counter({("bank_only", 0): 1})
    assert votes == Counter({1: 2})
