import json

import numpy as np
import pytest

from scripts import e66b_resumable_memory as memory
from scripts.gpu.train_beside_like_text import memory_pass


def test_resumed_memory_matches_all_native_probabilities(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(85)
    for part, n in [("train", 549), ("dev", 69), ("test", 69)]:
        np.save(data / (part + "_tokens.npy"), rng.integers(0, 32, n, dtype=np.int32))
    (data / "manifest.json").write_text(
        json.dumps(
            dict(dev_tokens=69, test_tokens=69, dev_characters=124, test_characters=103)
        )
    )

    def tok(*args, **kwargs):
        return {"input_ids": [7]}

    memory_pass(data, tok, 32, 7, lambda _: None)
    expected = memory.read(data / "memory.json")
    data.joinpath("memory.npz").rename(data / "native.npz")
    args = (data, tmp_path / "state", "toy", tok, 32, 7)
    assert memory.run(*args, lambda n: n >= 141, chunk=47, interval=188) == 75
    restored = memory.read(tmp_path / "state/roll/progress.json")
    assert restored["tokens"] == 141
    with pytest.raises(ValueError, match="binding"):
        memory.run(data, tmp_path / "state", "changed", tok, 32, 7, lambda _: False)
    # Interruption between old and new directory renames is recoverable.
    (tmp_path / "state/roll").rename(tmp_path / "state/roll.old")
    assert memory.run(*args, lambda _: False, chunk=47, interval=188) == 0
    assert memory.compare_prefix(data / "native.npz", data / "memory.npz") == 549
    with np.load(data / "native.npz") as native, np.load(
        data / "memory.npz"
    ) as resumed:
        assert set(native.files) == set(resumed.files)
        for k in native:
            np.testing.assert_array_equal(native[k], resumed[k])
    got = memory.read(data / "memory.json")
    for k in expected.keys() - {"seconds"}:
        assert expected[k] == got[k]


def test_resource_admission_and_locks(tmp_path, monkeypatch):
    import os
    from scripts import e66b_setting_b_owner as station

    stats = dict(host_free=56 * station.GIB, disk_free=500 * station.GIB)
    assert station.room("memory", stats, False, 10, [123])
    assert not station.room("memory", stats, True, 23000, [])
    assert station.room("plain", stats, False, 23000, [])
    assert not station.room("beside", stats, False, 23000, [123])
    assert not station.room("plain", stats, True, 23000, [])
    assert not station.room("plain", stats, False, 1000, [])
    assert not station.room("memory", dict(stats, disk_free=station.DISK), False, 0, [])
    gpu_lock = tmp_path / "gpu.lock"
    claim = tmp_path / "claim.json"
    monkeypatch.setattr(station, "GPU_LOCK", gpu_lock)
    monkeypatch.setattr(station, "CLAIM", claim)
    with station.lock(gpu_lock) as owner, station.lock(gpu_lock) as duplicate:
        assert owner and duplicate is None
        assert not station.claimed()
        claim.write_text(json.dumps({"pid": os.getpid(), "reason": "test"}))
        assert station.claimed()
    with station.lock(gpu_lock) as next_owner:
        assert next_owner


def test_orphan_network_evaluation_after_checkpoint(tmp_path, monkeypatch):
    from scripts import e66b_setting_b_owner as station

    (tmp_path / "checkpoint.pt").touch()
    (tmp_path / "checkpoint.next.pt").touch()
    evals = tmp_path / "evals"
    evals.mkdir()
    rows = [{"step": n, "trained_seconds": n * 20.0} for n in (0, 15, 30)]
    ledger = tmp_path / "log.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"ste')
    for row in rows:
        (evals / f"step_{row['step']:08d}.npz").touch()
    monkeypatch.setattr(station, "checkpoint", lambda _: (15, 300.01, 25829888))
    assert not station.reconcile(tmp_path)
    assert [json.loads(s) for s in ledger.read_text().splitlines()] == rows[:2]
    assert len(list(evals.glob("*.npz"))) == 2
    assert not (tmp_path / "checkpoint.next.pt").exists()
    assert not station.reconcile(tmp_path)
    (tmp_path / "checkpoint.pt").unlink()
    assert not station.reconcile(tmp_path)
    assert not ledger.read_text() and not list(evals.iterdir())


def test_real_child_yields_gpu_to_visual_owner(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from scripts import e66b_setting_b_owner as station

    claim = tmp_path / "visual.json"
    gpu = tmp_path / "gpu.lock"
    monkeypatch.setattr(station, "RUN", tmp_path)
    monkeypatch.setattr(station, "GPU_LOCK", gpu)
    monkeypatch.setattr(station, "CLAIM", claim)
    monkeypatch.setattr(station, "gpu_status", lambda: (23500, []))
    monkeypatch.setattr(
        station,
        "resources",
        lambda: {"host_free": 100 * station.GIB, "disk_free": 500 * station.GIB},
    )
    real_popen = subprocess.Popen

    def child_then_claim(cmd, **kwargs):
        child = real_popen(
            [sys.executable, "-c", "import time; time.sleep(120)"], **kwargs
        )
        claim.write_text(json.dumps({"pid": os.getpid(), "reason": "visual fit"}))
        return child

    monkeypatch.setattr(station.subprocess, "Popen", child_then_claim)
    with station.lock(gpu) as card, station.lock(tmp_path / "owner.lock") as owner:
        assert not station.launch(
            "plain", owner.fileno(), card.fileno(), {"free_gpu_mib": 23500}
        )
    status = station.read(tmp_path / "status.json")
    assert status["status"] == "yielded" and status["returncode"] == -15
    assert not station.Path(f"/proc/{status['child']}").exists()
    with station.lock(gpu) as successor:
        assert successor
