"""Edge cases plus a second exact solver applied to the sealed paired panel."""

from collections import defaultdict
from itertools import product
from math import prod

from scripts.audit_history_scope_failures import ARMS, PAGES, arm_result, audit, best_local


def vector(a, b, c, stop=True):
    return ((a, True), (b, True), (c, stop))


def question(cue, intended, target):
    return dict(chosen={"reader": cue}, intended=intended, target=target)


def test_route_alias_is_a_physical_success():
    a, b = vector("a", "shared", "a"), vector("b", "shared", "b")
    pair = [question(0, 1, a), question(2, 2, b)]
    mapping = {0: a, 1: a, 2: b}
    rec = arm_result(pair, "reader", mapping)
    assert rec["stage"] == "success" and rec["flags"]["off_intent"]
    assert not rec["flags"]["off_intent_failure"]
    assert best_local(pair, mapping, True)["replies"]["hits"] == 4


def test_overlap_of_collapsed_choice_and_intended_physical_failure():
    a, b = vector("x", "y", "z"), vector("x", "y", "w")
    pair = [question(0, 0, a), question(0, 1, b)]
    rec = arm_result(pair, "reader", {0: vector("bad", "y", "z", stop=False)})
    assert rec["stage"] == "common_cue_different_targets"
    assert all(rec["flags"][k] for k in ("off_intent_failure", "intended_wrong_pixels", "intended_missing_stop"))
    assert rec["requests"][0]["missing_stop"] == [PAGES[2]]


def test_intended_only_error_and_identical_targets():
    a = vector("x", "y", "z")
    pair = [question(0, 0, a), question(1, 1, a)]
    mapping = {0: a, 1: vector("x", "y", "z", stop=False)}
    rec = arm_result(pair, "reader", mapping)
    assert rec["stage"] == "intended_cue_physical" and not rec["flags"]["intended_wrong_pixels"]
    assert best_local(pair, mapping, True)["pairs"]["hits"] == 1


def test_every_global_and_face_ceiling_by_enumerating_assignments():
    data = audit()
    records = data["frames"]
    realizable = {tuple(pixels for pixels, stop in v) for v in data["response_map"].values()
                  if all(stop for pixels, stop in v)}
    for group, table in data["tables"].items():
        frames = [f for f in records if group == "pooled" or group == f'{f["lang"]}/{f["face"]}']
        for arm in ("input_pixels", *ARMS):
            # Encode successes as two bits per pair, enumerate the Cartesian product
            # of target choices per state, and count adjacent successful bits.
            masks = defaultdict(dict)
            for i, frame in enumerate(frames):
                for j, q in enumerate(frame["requests"]):
                    target = tuple(q["target"])
                    state = q["input"] if arm == "input_pixels" else frame["arms"][arm]["requests"][j]["cue"]
                    possible = masks[state]
                    if target in realizable:
                        possible[target] = possible.get(target, 0) | (1 << (2*i+j))
            options = [list(m.values()) or [0] for m in masks.values()]
            assert prod(map(len, options)) <= 10000
            max_q = max_p = 0
            first_bits = sum(1 << (2*i) for i in range(len(frames)))
            for choice in product(*options):
                bits = sum(choice)  # distinct states own disjoint query positions
                max_q = max(max_q, bits.bit_count())
                max_p = max(max_p, (bits & (bits >> 1) & first_bits).bit_count())
            reported = table["ceilings"][arm]
            assert (max_q, max_p) == (reported["max_questions"], reported["max_pairs"])
