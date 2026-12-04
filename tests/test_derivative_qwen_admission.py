import pytest

from scripts import queue_derivative_qwen as queue


def receipt():
    return dict(
        qwen_go=True,
        INVOCATION_ID="a" * 32,
        SERVICE_RESULT="success",
        EXIT_CODE="exited",
        EXIT_STATUS="0",
        unit="ilm-derivative-native-freeze.service",
        native_sha256="d" * 64,
    )


def check(record):
    return queue.gate(
        record, dict(invocation="a" * 32, unit="ilm-derivative-native-freeze")
    )


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("qwen_go", False),
        ("qwen_go", 1),
        ("SERVICE_RESULT", "failed"),
        ("EXIT_CODE", "killed"),
        ("EXIT_STATUS", "1"),
        ("INVOCATION_ID", "b" * 32),
        ("INVOCATION_ID", ""),
        ("native_sha256", "invalid"),
        ("unit", "other.service"),
    ],
)
def test_failed_authorization(field, wrong):
    with pytest.raises(ValueError):
        check(receipt() | {field: wrong})


def test_requires_explicit_exit_status():
    r = receipt()
    del r["EXIT_STATUS"]
    with pytest.raises(ValueError):
        check(r)
    assert check(receipt()) == "d" * 64
    assert check(receipt() | {"EXIT_STATUS": "SUCCESS"}) == "d" * 64


def test_absent_receipt_waits_without_loading_model(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "UPSTREAM", tmp_path)
    monkeypatch.setattr(queue, "WORK", tmp_path / "qwen")
    monkeypatch.setattr(
        queue, "availability", lambda: pytest.fail("Unexpected admission")
    )
    queue.admit()
    assert list(tmp_path.iterdir()) == []


def test_wrong_native_sha_blocks_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "UPSTREAM", tmp_path)
    monkeypatch.setattr(queue.data, "NATIVE", tmp_path / "release")
    queue.write(tmp_path / "native_exit.json", receipt())
    queue.write(
        tmp_path / "native_launched.json",
        dict(unit="ilm-derivative-native-freeze", invocation="a" * 32),
    )
    queue.write(queue.data.NATIVE / "freeze.json", {"fixture": True})
    monkeypatch.setattr(queue, "closure", lambda h: pytest.fail("Unexpected worker"))
    with pytest.raises(ValueError, match="differs"):
        queue.worker()
