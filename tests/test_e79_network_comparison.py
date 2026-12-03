import hashlib
import json

import numpy as np
import pytest

from scripts.e79_network_comparison import compare_at_checkpoints, verified_curve


def point(loss, ratio, seconds):
    return dict(test=loss, arithmetic_over_the_learners=ratio, trained_seconds=seconds)


def test_budget_is_distinct_from_numerical_factor():
    for elapsed, completed in ((4000, False), (7200, True)):
        result = compare_at_checkpoints([point(2.1, 7, elapsed)], 2.)
        assert result["held"] == completed
        assert result["factor_supported_at_checkpoints"] is None
        assert result["observed_ratio_first_reaching"] is None
    assert compare_at_checkpoints([point(2.1, 51, 7200)], 2.)["factor_supported_at_checkpoints"]


@pytest.mark.parametrize("low,high,expected", [(1, 2, False), (49, 53, None), (50, 55, True)])
def test_bracketed_crossing(low, high, expected):
    result = compare_at_checkpoints([point(2.1, low, 10), point(1.9, high, 20)], 2.)
    assert result["between"] == [low, high]
    assert result["factor_supported_at_checkpoints"] is expected


def test_bound_arrays_and_recomputed_curve(tmp_path):
    run, network = tmp_path / "learner", tmp_path / "net"
    run.mkdir()
    data, evals = network / "data", network / "plain/evals"
    data.mkdir(parents=True)
    evals.mkdir(parents=True)
    stream = np.arange(5, dtype=np.int32)
    probs = np.full(4, .25)
    hashes = {}
    man = dict(train_tokens=48)
    for part in ("dev", "test"):
        np.save(data / f"{part}_tokens.npy", stream)
        hashes[f"{part}_tokens"] = hashlib.sha256(stream).hexdigest()
        man[f"{part}_tokens"] = man[f"{part}_characters"] = len(stream)
    man["sha256"] = hashes
    (data / "manifest.json").write_text(json.dumps(man))
    (run / "run.json").write_text(json.dumps(dict(data_sha256=hashes)))
    logs = dict(mode="plain", step=1, tokens_seen=10, trained_seconds=2,
                bits_per_character={p: {"network": 2.} for p in ("dev", "test")})
    (network / "plain/log.jsonl").write_text(json.dumps(logs))
    np.savez(evals / "step_00000001.npz", dev=probs, test=probs)
    assert verified_curve(run, network, "", 48, 2, 3)[1][0]["test"] == 2.
    np.savez(evals / "step_00000001.npz", dev=probs, test=probs / 2)
    with pytest.raises(ValueError, match="disagrees"):
        verified_curve(run, network, "", 48, 2, 3)
    np.save(data / "test_tokens.npy", stream + 1)
    with pytest.raises(ValueError, match="Changed held"):
        verified_curve(run, network, "", 48, 2, 3)
