from contextlib import contextmanager
import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts import compare_derivative_qwen as relay
from scripts import observe_derivative_board_energy as energy


def test_success_and_read_uncertainty():
    def sample(mj, start, end):
        return dict(
            uuid="GPU-test",
            millijoules=mj,
            monotonic_start_ns=start,
            monotonic_end_ns=end,
        )

    begin = sample(2200, 0, 100)
    finish = sample(3450, 1_000_000_100, 1_000_000_200)
    r = energy.difference(begin, finish)
    assert r == dict(
        joules=1.25,
        device="GPU-test",
        interval_min_seconds=1.0,
        interval_max_seconds=1.0000002,
    )
    assert energy.difference(begin, finish | {"uuid": "GPU-other"})["joules"] is None
    assert energy.difference(begin, finish | {"millijoules": 10})["joules"] is None


@pytest.mark.parametrize("fault", ["timeout", "nvml", "invalid"])
def test_failed_counter_preserves_server_and_every_request(
    tmp_path, monkeypatch, fault
):
    events = []

    def run(*args, **kwargs):
        events.append("sample")
        if fault == "timeout":
            raise subprocess.TimeoutExpired(["probe"], 2)
        if fault == "invalid":
            return SimpleNamespace(
                returncode=0, stdout='{"millijoules": true, "uuid":"g"}'
            )
        return SimpleNamespace(returncode=1, stderr="NVML status 18")

    monkeypatch.setattr(energy.subprocess, "run", run)

    @contextmanager
    def server(*args):
        events.append("start")
        yield "fake", "fixture"
        events.append("shutdown")

    def collect(folder, url, body, *, post):
        events.append(body)
        return {"status": "ok"}

    cgroup = tmp_path / "cg"
    cgroup.mkdir()
    for k in (
        "memory.max",
        "memory.peak",
        "memory.swap.max",
        "memory.swap.peak",
        "cpu.max",
        "cpu.stat",
    ):
        (cgroup / k).write_text("0")
    monkeypatch.setattr(relay, "WORK", tmp_path)
    monkeypatch.setattr(relay.previous.service, "cgroup", lambda: cgroup)
    monkeypatch.setattr(relay.wire, "software", lambda core: {})
    monkeypatch.setattr(relay.wire, "private_server", server)
    monkeypatch.setattr(relay.wire, "collect", collect)
    monkeypatch.setattr(relay.previous, "observation", lambda url: 0)
    cases = [dict(id=str(i), split="dev") for i in range(48)]
    bodies = [str(i).encode() for i in range(48)]
    relay.collect(cases, bodies, None)
    assert events == ["sample", "start", *bodies, "shutdown", "sample"]
    got = json.loads((tmp_path / "board_energy.json").read_bytes())
    assert got["server_context_completed"] and got["joules"] is None
    assert (
        "error" in got["start"]
        and "error" in got["end"]
        and got["cpu_package_joules"] is None
    )
    assert relay.collect(cases, bodies, None)["version"] == "fixture"
    assert len(events) == 52
