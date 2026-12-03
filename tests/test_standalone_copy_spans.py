"""Independent forward enumeration of actual edited sequences on small alphabets."""

from collections import deque
from itertools import product

from scripts.measure_standalone_copy_spans import copy_prefixes, optimal, replay


def brute(fields, target):
    sentence = fields["sentence"]
    # Enumerate literal field slices, not target-prefix witnesses. Keep every
    # distinct cost pair at a state. An action advances at least one cursor.
    chunks = {
        v[a:b]
        for v in fields.values()
        for a in range(len(v))
        for b in range(a + 1, len(v) + 1)
    }
    chunks.add(())
    queue = deque([(0, (), 0, 0)])
    seen = set(queue)
    finished = []
    while queue:
        i, out, edits, copies = queue.popleft()
        if (i, out) == (len(sentence), target):
            finished.append((edits, copies))
            continue
        branches = []
        if i < len(sentence):
            branches.append((i + 1, out + sentence[i : i + 1], edits, copies))
        for end in range(i, len(sentence) + 1):
            for piece in chunks:
                if end > i or piece:
                    branches.append((end, out + piece, edits + 1, copies + bool(piece)))
        for state in branches:
            prefix = state[1]
            if prefix == target[: len(prefix)] and state not in seen:
                seen.add(state)
                queue.append(state)
    return finished


def compare(fields, target):
    costs = brute(fields, target)
    prefixes = copy_prefixes(fields, target)
    for copies_first in [False, True]:
        plan = optimal(fields["sentence"], target, prefixes, copies_first=copies_first)
        if not costs:
            assert plan is None
            continue
        assert replay(fields, plan) == target
        actual = len(plan), sum(e["copy"] is not None for e in plan)
        assert actual == min(
            costs, key=lambda cost: cost[::-1] if copies_first else cost
        )
        if not copies_first:
            assert [len(plan) <= budget for budget in range(3)] == [
                any(e <= budget for e, _ in costs) for budget in range(3)
            ]


def test_exhaustive_binary_sequences_through_length_three():
    strings = [tuple(s) for n in range(4) for s in product("ab", repeat=n)]
    for sentence in strings:
        for target in strings:
            for title, before in [
                ((), ()),
                (("a",), ("b",)),
                (("a", "b"), ()),
                (("b", "b", "a"), ("b", "a")),
            ]:
                compare(dict(sentence=sentence, title=title, before=before), target)


def test_deletions_can_trade_more_edits_for_fewer_copies():
    fields = dict(sentence=tuple("PxQyR"), title=tuple("xy"))
    target = tuple("xy")
    compare(fields, target)
    prefix = copy_prefixes(fields, target)
    cheap = optimal(fields["sentence"], target, prefix, copies_first=False)
    assert len(cheap) == 1 and cheap[0]["copy"]
    no_copy = optimal(fields["sentence"], target, prefix, copies_first=True)
    assert len(no_copy) == 3 and all(e["copy"] is None for e in no_copy)


def test_three_unrelated_copies_and_absent_surface():
    fields = dict(sentence=(), title=("x",), section=("y",), after=("z",))
    for target in [tuple("zyx"), tuple("zz"), tuple("zw")]:
        compare(fields, target)
    plan = optimal(
        (), tuple("zyx"), copy_prefixes(fields, tuple("zyx")), copies_first=False
    )
    assert len(plan) == 3 and all(e["remove"] == [0, 0] for e in plan)
