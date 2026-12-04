import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest

from scripts.derivative_training_reservation import recover_after_exit, reserve


@pytest.fixture
def owner(tmp_path, monkeypatch):
    marker = tmp_path / "e66b_like_text" / "visual_priority.json"
    marker.parent.mkdir()
    invocation = uuid4().hex
    monkeypatch.setenv("INVOCATION_ID", invocation)
    return tmp_path, marker, invocation


def test_foreign_reservation_is_preserved(owner):
    artifacts, marker, invocation = owner
    marker.write_text("another project")
    with pytest.raises(FileExistsError), reserve(artifacts):
        pytest.fail("Reserved an occupied GPU")
    assert marker.read_text() == "another project"
    assert recover_after_exit(artifacts, invocation) == "no outstanding claim"


def test_successful_exit(owner):
    artifacts, marker, invocation = owner
    with reserve(artifacts):
        assert marker.exists()
        assert recover_after_exit(artifacts, invocation) == "GPU lock is held"
    assert not marker.exists()
    assert recover_after_exit(artifacts, invocation) == "no outstanding claim"


@pytest.mark.parametrize("replaced", [False, True])
def test_process_kill_and_exact_owner_recovery(owner, replaced):
    artifacts, marker, invocation = owner
    program = """
from pathlib import Path
import signal, sys
from scripts.derivative_training_reservation import reserve
with reserve(Path(sys.argv[1])):
    print("ready", flush=True)
    signal.pause()
"""
    with subprocess.Popen([sys.executable, "-c", program, str(artifacts)],
                          stdout=subprocess.PIPE, text=True,
                          cwd=Path(__file__).resolve().parents[1]) as process:
        try:
            assert process.stdout.readline().strip() == "ready"
        finally:
            process.kill()
            process.wait(timeout=10)
    assert marker.exists()
    assert recover_after_exit(artifacts, uuid4().hex) == "no outstanding claim"
    if replaced:
        successor = marker.with_suffix(".replacement")
        successor.write_bytes(marker.read_bytes())
        os.replace(successor, marker)
    result = recover_after_exit(artifacts, invocation)
    assert result == ("no matching reservation" if replaced else "released")
    assert marker.exists() == replaced
    assert recover_after_exit(artifacts, invocation) == "no outstanding claim"
