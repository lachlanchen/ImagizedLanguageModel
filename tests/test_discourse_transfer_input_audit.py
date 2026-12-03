from types import SimpleNamespace
from scripts.audit_discourse_transfer_inputs import terminal_cycle, ending


def test_repeated_suffix_counts_partial_cycle_and_requires_three_periods():
    assert terminal_cycle([9, 8] + [1, 2] * 7 + [1]) == (15, 2)
    assert terminal_cycle([1] * 100) == (100, 1)
    assert terminal_cycle(list(range(8)) * 2) == (0, 0)
    assert terminal_cycle([1] * 11) == (0, 0)


def test_ellipsis_and_lexically_attached_period_have_distinct_support():
    index = SimpleNamespace(edits=SimpleNamespace(marks={1}))
    terminal = {1: "period"}
    assert ending((1,), index, terminal) == "standalone_period"
    assert (
        ending((1, 1, 1), index, terminal) == "punctuation_only_sequence_ending_period"
    )
    assert ending((2, 1), index, terminal) == "attached_period"
