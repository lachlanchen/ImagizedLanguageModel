"""GPU0 ownership for the definition fit and its systemd exit handler."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
from uuid import uuid4


@contextmanager
def _gpu_lock(artifacts):
    with (artifacts / "ilm_gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _paths(artifacts, invocation):
    if not re.fullmatch(r"[0-9a-f]{32}", invocation):
        raise ValueError("Expected a systemd invocation ID")
    marker = artifacts / "e66b_like_text" / "visual_priority.json"
    claim = artifacts / "derivative_mask_queue" / "claims" / invocation
    return marker, claim


def _release(marker, claim):
    try:
        owned = os.path.samestat(claim.lstat(), marker.lstat())
    except FileNotFoundError:
        owned = False
    if owned:
        marker.unlink()
    claim.unlink(missing_ok=True)
    return "released" if owned else "no matching reservation"


@contextmanager
def reserve(artifacts: Path):
    invocation = os.environ.get("INVOCATION_ID") or uuid4().hex
    marker, claim = _paths(artifacts, invocation)
    with _gpu_lock(artifacts):
        claim.parent.mkdir(parents=True, exist_ok=True)
        with claim.open("x") as stream:
            try:
                json.dump({"reason": "Pictured derivative definitions", "pid": os.getpid(),
                           "invocation": invocation}, stream)
                stream.flush()
                # Publish the finished record without replacing another owner's marker.
                os.link(claim, marker)
                yield
            finally:
                _release(marker, claim)


def recover_after_exit(artifacts: Path, invocation: str):
    marker, claim = _paths(artifacts, invocation)
    if not claim.exists():
        return "no outstanding claim"
    try:
        with _gpu_lock(artifacts):
            return _release(marker, claim)
    except BlockingIOError:
        return "GPU lock is held"
