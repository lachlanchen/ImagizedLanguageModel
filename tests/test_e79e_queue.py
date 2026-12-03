import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts import e79e_queue as queue


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_registered_flags_and_terminal_gate(tmp_path, monkeypatch):
    assert queue.SETTINGS == ("B", "A")
    for setting in queue.SETTINGS:
        flags = queue.flags(setting)
        parsed = dict(zip(flags[::2], flags[1::2]))
        assert parsed["--eval-minutes"] == "0.25" and parsed["--hours"] == "2"
        assert parsed["--seed"] == "0" and parsed["--mode"] == "plain"
        assert Path(parsed["--out"]).name == "plain_early"
        assert Path(parsed["--data"]).name == setting
        assert parsed["--out"] != str(queue.WORK / f"setting_{setting}/plain")
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(queue.station, "RUN", tmp_path / "setting_B")
    put(tmp_path / "setting_B.json", {"setting": "B"})
    state = tmp_path / "setting_B/status.json"
    assert not queue.terminal_b()
    put(state, {"stage": "audit", "status": "running"})
    assert not queue.terminal_b()
    put(state, {"stage": "audit", "status": "complete", "result_sha256": "invalid"})
    with pytest.raises(ValueError, match="digest"):
        queue.terminal_b()
    put(
        state,
        {
            "stage": "audit",
            "status": "complete",
            "result_sha256": queue.digest(tmp_path / "setting_B.json"),
        },
    )
    assert queue.terminal_b()


def test_external_stop_waits_for_checkpoint_rename(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    monkeypatch.setattr(queue, "arm", lambda _: tmp_path)
    monkeypatch.setattr(queue, "checkpoint", lambda p: (*json.loads(p.read_bytes()), 1))
    monkeypatch.setattr(queue.station, "claimed", lambda: False)
    monkeypatch.setattr(
        queue.station,
        "resources",
        lambda: {
            "host_free": 50 * queue.station.GIB,
            "disk_free": 100 * queue.station.GIB,
        },
    )
    monkeypatch.setattr(queue.station, "gpu_status", lambda: (23000, []))
    # The log and probability file already exist while the older checkpoint still owns the name.
    ck = tmp_path / "checkpoint.pt"
    put(ck, [8, 285.0])
    put(tmp_path / "evals/step_00000009.npz", {})
    (tmp_path / "log.jsonl").write_text(
        json.dumps({"step": 9, "trained_seconds": 300.0}) + "\n"
    )
    assert not queue.saved_endpoint(tmp_path)
    put(ck, [9, 299.997])
    assert not queue.saved_endpoint(tmp_path)
    put(ck, [8, 285.0])
    real_popen = subprocess.Popen

    def simulate(_, **kw):
        script = "import json,os,pathlib,time; p=pathlib.Path('checkpoint.next.pt');time.sleep(.3);p.write_text(json.dumps([9,300.008]));os.replace(p,'checkpoint.pt');time.sleep(10)"
        return real_popen([sys.executable, "-c", script], cwd=tmp_path)

    monkeypatch.setattr(queue.subprocess, "Popen", simulate)
    assert queue.measure("B", (), {})
    assert queue.saved_endpoint(tmp_path)
    assert not Path(f"/proc/{queue.read(tmp_path/'status.json')['child']}").exists()


@pytest.mark.parametrize("reference,eligible", [(1.05, True), (1.05001, False)])
def test_per_setting_gate_and_probabilities(tmp_path, monkeypatch, reference, eligible):
    monkeypatch.setattr(queue, "WORK", tmp_path)
    out = queue.arm("A")
    put(
        tmp_path / "A/manifest.json",
        dict(dev_tokens=4, test_tokens=4, dev_characters=4, test_characters=4),
    )
    put(out / "activation.json", {})
    put(out / "checkpoint.pt", {})
    (out / "evals").mkdir()
    monkeypatch.setattr(queue, "checkpoint", lambda p: (20, 300.017, 1))
    rows = []
    for step in range(21):
        p = np.full(3, 0.5, dtype=np.float32)
        np.savez(out / "evals" / f"step_{step:08d}.npz", dev=p, test=p)
        rows.append(
            dict(
                mode="plain",
                step=step,
                trained_seconds=15 * step,
                tokens_seen=step * 16384,
                bits_per_character={s: {"network": 1.0} for s in ["test", "dev"]},
            )
        )
    (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    active = {
        "plain_baseline": {"step": 132, "seconds": 300, "test": {"network": reference}}
    }
    assert queue.seal("A", active)["eligible"] == eligible
    result = queue.read(out / "qualification.json")
    assert ("qualified_curve" in result) == eligible
    assert len(result["evals_sha256"]) == 21
    if eligible:
        assert (
            result["qualified_curve"][-1]["network_operations"]
            == 167562240 * 20 * 16384
        )
    # The nearest observation can precede the one that stops training.
    rows[-2]["trained_seconds"], rows[-1]["trained_seconds"] = 299.8, 315.1
    assert queue.evaluate_gate(rows, active["plain_baseline"])["early_step"] == 19
