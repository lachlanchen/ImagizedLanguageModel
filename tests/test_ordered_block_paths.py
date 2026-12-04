import numpy as np
import pytest

from scripts.diagnose_ordered_block_paths import one_path, position_scores


def test_margin_certificate_ignores_per_position_constants_and_ties():
    gold = np.asarray([[0, 4, 1], [4, 1, 0], [0, 1, 1]], np.float32)
    pred = gold + [[54, 54, 54], [-5, 1, 1], [0, 0, 0]]
    c, g, p, valid, m, osc = position_scores(gold, pred, np.array([1, 0, 1]))
    assert c.tolist() == [True, False, False]
    assert g.tolist() == [True, True, True]
    assert p.tolist() == [True, False, True]
    assert m.tolist() == [3.0, 3.0, 0.0]
    assert osc.tolist() == [0.0, 6.0, 0.0]
    assert valid.tolist() == [0, 1, 2]


def setup(target, wrong=None):
    labels = [1] * len(target) + [0]
    labels.extend([-1] * (-len(labels) % 4))
    ix = np.asarray(labels).reshape(-1, 4)
    mask = ix != -1
    g = np.zeros((*ix.shape, 2))
    flat = g.reshape(-1, 2)
    for i, k in enumerate(labels):
        if k >= 0:
            flat[i, k] = 4
    p = g.copy()
    if wrong is not None:
        p.reshape(-1, 2)[wrong] = [6, 0]
    zs = np.zeros((len(ix), 64), np.float32)
    return dict(
        valid=mask,
        target_indices=ix,
        gold_blocks=zs,
        predicted_blocks=zs,
        logits=g,
        predicted_logits=p,
        local_gold_prefix_logits=p,
    ), zs


def test_first_open_error_at_the_gold_prefix():
    d, z = setup("AAAAA", wrong=4)
    row, _ = one_path(d, list("AAAAA"), list("AAAA"), "eos", (None, "A"), z)
    assert row["open_first_error"] == row["predicted_first_error"] == 4
    assert row["gold_first_error"] is None and row["observed_prefix_matches"]
    assert (
        row["first_failure"] == "predicted_state_error" and not row["fully_certified"]
    )


def test_long_target_retained_with_cap_and_unavailable_future():
    d, z = setup("A" * 204)
    d["predicted_logits"][49:] = np.nan
    row, _ = one_path(d, list("A" * 204), list("A" * 192), "cap", (None, "A"), z[:49])
    assert row["events"] == 193 and row["full_reference_events"] == 205
    assert row["observed_prefix_matches"] and row["cap_limited"]
    assert not row["fully_certified"] and row["first_failure"] == "length_cap"
