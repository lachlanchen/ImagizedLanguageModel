import base64
import gzip
import json
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from ilm import derivative_ink as ink
from scripts import compare_unlisted_head_qwen as run
from scripts import queue_unlisted_head_qwen as queue


def test_requires_exact_success_and_producer_go():
    unit = queue.NATIVE_UNIT
    launch = dict(unit=unit, invocation="c" * 32)
    end = dict(
        unit=unit,
        INVOCATION_ID=launch["invocation"],
        qwen_go=True,
        SERVICE_RESULT="success",
        EXIT_STATUS="0",
        EXIT_CODE="exited",
        native_sha256="d" * 64,
        serving_sha256="a" * 64,
        availability_sha256=queue.AVAIL,
    )
    assert queue.gate(end, launch) == ("d" * 64, "a" * 64)
    assert queue.gate(dict(end, EXIT_STATUS="SUCCESS"), launch) == queue.gate(
        end, launch
    )
    for k, val in dict(
        SERVICE_RESULT="failed",
        EXIT_STATUS="1",
        EXIT_CODE="killed",
        qwen_go=False,
        availability_sha256="a" * 64,
        INVOCATION_ID="a" * 32,
        unit="other.service",
        native_sha256="",
    ).items():
        with pytest.raises(ValueError):
            queue.gate(dict(end, **{k: val}), launch)


def test_idle_check_never_starts_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "WORK", tmp_path / "this-job")
    monkeypatch.setattr(queue, "UPSTREAM", tmp_path / "native")
    monkeypatch.setattr(queue, "SERVING_WORK", tmp_path / "original-gpu")
    heavy = Mock(side_effect=AssertionError)
    monkeypatch.setattr(queue, "sources", heavy)
    monkeypatch.setattr(queue.prior, "availability", heavy)
    monkeypatch.setattr(queue.subprocess, "run", heavy)
    queue.admit()
    heavy.assert_not_called()


def test_finalization_preserves_real_caps_and_missing_responses_without_http(
    tmp_path, monkeypatch
):
    work = tmp_path / "work"
    public = tmp_path / "public"
    monkeypatch.setattr(run, "WORK", work)
    monkeypatch.setattr(run, "PUBLIC", public)
    # A missing page shares a real capped head reply. A second source has an
    # interrupted head attempt and an unattempted page when the service exits.
    surface = [
        ink.answer("starkly"),
        ink.answer("aloft"),
        ink.source("aloft", "loft", "a-", "fixture"),
    ]
    bodies = [
        run.panel.heads.head_request(png)
        if i < 2
        else run.panel.heads.earlier.request(png)
        for i, png in enumerate(surface)
    ]
    physical = [
        dict(
            physical_id=i,
            request_sha256=run.wire.digest(body),
            request_member=f"{i:03d}.request.json",
            first_case="one" if i == 1 else "two",
            first_arm="page" if i == 3 else "head",
        )
        for i, body in enumerate(bodies, 1)
    ]
    calls = {i + 1: b for i, b in enumerate(bodies)}
    a = dict(physical[0], reused=False, head_fallback=False)
    b = dict(physical[1], reused=False, head_fallback=False)
    c = dict(physical[2], reused=False, head_fallback=False)
    cases = [
        dict(
            id="one",
            page_png=None,
            arms=dict(head=a, page=dict(a, reused=True, head_fallback=True)),
        ),
        dict(id="two", page_png=run.wire.digest(surface[2]), arms=dict(head=b, page=c)),
    ]
    for i in [1, 2]:
        p = work / f"{i:03d}"
        p.mkdir(parents=True)
        (p / "attempt.json").write_bytes(
            run.wire.compact(dict(request_sha256=physical[i - 1]["request_sha256"]))
        )
    http = run.wire.compact(
        dict(
            message=dict(content="fixture text"),
            done=True,
            done_reason="length",
            eval_count=256,
        )
    )
    rec = dict(
        status="ok",
        seconds=1.5,
        http=200,
        error=None,
        body64=base64.b64encode(http).decode(),
    )
    (work / "001/wire.json.gz").write_bytes(
        gzip.compress(run.wire.compact(rec), mtime=0)
    )

    def refuse_http(*args, **kwargs):
        raise AssertionError("unexpected HTTP request")

    monkeypatch.setattr(
        run.primary.previous.requests.sessions.Session, "request", refuse_http
    )
    core = run.wire.runtime()
    public.mkdir()
    (public / "requests.json").write_text("{}")
    (public / "requests.zip").write_bytes(run.panel.heads.archive({}))
    kwargs = (dict(physical=physical, cases=cases), calls, {}, core)
    assert run.finalize(*kwargs) == run.finalize(*kwargs)
    result = json.loads((public / "responses.json").read_bytes())["cases"]
    first = result[0]["arms"]
    for k in (
        "text",
        "png",
        "stop",
        "status",
        "request_sha256",
        "http_sha256",
        "utf8_sha256",
        "http_seconds",
    ):
        assert first["head"][k] == first["page"][k]
    assert first["head"]["stop"] == "cap" and first["page"]["head_fallback"]
    assert (
        result[1]["arms"]["head"]["status"] == "interrupted"
        and result[1]["arms"]["page"]["status"] == "unattempted"
    )
    cost = json.loads((public / "cost.json").read_bytes())
    assert cost["all"]["http_seconds"] == {"sum": 1.5, "observed": 1}
    with ZipFile(public / "raw.zip") as raw:
        assert raw.read("001.http") == http and raw.read("001.utf8") == b"fixture text"
    assert json.loads((public / "freeze.json").read_bytes())["attempted"] == 2
