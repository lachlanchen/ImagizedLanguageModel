"""Seal the original TLA GPU invocation from durable request records without model access."""

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re

from scripts import compare_tla_qwen as q
from scripts.etym import tla_translation_data as d

RES = (
    "2568965030d5a0b651654ee376cb52d372f6798e33f10456dabc02e34f0367df",
    "477390d1e97a1f78e8616f2e4dcec6aa357fce33f77dd6430c9cb8fee50f78e7",
)


def seal():
    base = q.PUBLIC
    work = q.WORK
    plan = q.old.read(base / "plan.json")
    assert plan["code_sha256"] == d.file_hash(q.__file__)
    assert plan["primary_sha256"] == q.PRIMARY_SHA
    joint = d.file_hash(base / "plan.json")
    original_log = work / "ollama.log"
    log = original_log.read_text()
    journal = [
        json.loads(l)
        for l in (work / "service-journal.jsonl").read_bytes().splitlines()
    ]
    start = next(
        e
        for e in journal
        if e.get("USER_INVOCATION_ID") == "c01c6fc117f84d5399ae631257b27e8a"
        and e["MESSAGE"].startswith("Started ")
    )
    oom = next(e for e in journal if "killed by the OOM killer" in e["MESSAGE"])
    end = next(
        e
        for e in journal
        if e.get("CPU_USAGE_NSEC")
        and int(e["__MONOTONIC_TIMESTAMP"]) >= int(oom["__MONOTONIC_TIMESTAMP"])
    )
    assert "| 500 |" in log and "completion" in log and "EOF" in log
    assert "offloaded 37/37 layers to GPU" in log
    cases = []
    assets = {}
    bodies = {}
    missing = []
    for (split, src), spec in zip(q.selected(RES), plan["sources"], strict=True):
        folder = work / split / src.id
        assert q.old.read(folder / "request.json") == dict(
            plan_sha256=joint, source=src.id, payload_sha256=spec["request_sha256"]
        )
        status = folder / "record.json"
        if status.exists():
            rec = q.old.read(status)
            raw = (folder / "http.bin").read_bytes()
            assert raw and rec["http"] == 200 and rec["status"] == "ok"
        else:
            assert not (folder / "http.bin").exists()
            missing.append((split, src.id))
            rec = dict(
                status="interrupted",
                http=None,
                seconds=None,
                error="Host cgroup OOM during addressed request; server logged HTTP 500, no response body captured.",
            )
            raw = b""
        fields = q.old.raw_fields(raw)
        response = fields["text"].encode()
        png = q.old.previous.render(fields["text"])
        x, y = d.H(src.png), d.H(png)
        um, hm = split + "/" + src.id + ".utf8", split + "/" + src.id + ".http"
        assets[x + ".png"] = src.png
        assets[y + ".png"] = png
        bodies[um] = response
        bodies[hm] = raw
        cases.append(
            dict(
                id=src.id,
                split=split,
                source=x,
                png=y,
                stop=q.stop_reason(rec, fields),
                utf8_member=um,
                http_member=hm,
                http_captured=status.exists(),
                http_sha256=d.H(raw),
                utf8_sha256=d.H(response),
                **rec,
                **fields,
            )
        )
    assert missing == [("test", "tla:late_egyptian:8")]
    save = q.old.save
    save(base / "responses.json", q.old.dump(dict(cases=cases)))
    save(base / "pixels.zip", q.old.archive(assets))
    save(base / "raw.zip", q.old.archive(bodies))
    timings = [
        re.search(r"time=(\S+)", l).group(1)
        for l in log.splitlines()
        if "Listening on 127.0.0.1" in l or "llama-server completion error" in l
    ]
    assert len(timings) == 2
    elapsed = (
        datetime.fromisoformat(timings[-1]) - datetime.fromisoformat(timings[0])
    ).total_seconds()
    resources = dict(
        cpu_limit_cores=2,
        affinity=[4, 5],
        host_limit_bytes=10 * 2**30,
        cpu_seconds=int(end["CPU_USAGE_NSEC"]) / 1e9,
        host_peak_bytes=int(end["MEMORY_PEAK"]),
        swap_peak_bytes=int(end["MEMORY_SWAP_PEAK"]),
        service_seconds=(
            int(end["__MONOTONIC_TIMESTAMP"]) - int(start["__MONOTONIC_TIMESTAMP"])
        )
        / 1e6,
        server_listen_to_last_error_seconds=elapsed,
        post_requests=sum('"/api/chat"' in l for l in log.splitlines()),
        completion_bodies=len(cases) - len(missing),
        gpu_layer_offload="37/37",
        terminal_gpu_resident_bytes=None,
        runner_cuda_model_buffer_mib=4453.28,
        runner_log_sha256=d.file_hash(original_log),
        service_journal_sha256=d.file_hash(work / "service-journal.jsonl"),
        last_request_server_http=500,
        failure="oom-kill",
        gpu0_mib_after_service_exit=19,
    )
    assert resources["post_requests"] == 48
    names = ["plan.json", "responses.json", "pixels.zip", "raw.zip"]
    seal = dict(
        files={n: d.file_hash(base / n) for n in names},
        primary_sha256=q.PRIMARY_SHA,
        preparation_sha256=q.PREP_SHA,
        reservations=dict(zip(q.SPLITS, RES)),
        resources=resources,
        recovery_code_sha256=d.file_hash(Path(__file__)),
        stops=Counter(c["stop"] for c in cases),
        token_counts={
            k: sum(v["token_counts"][k] or 0 for v in cases)
            for k in cases[0]["token_counts"]
        },
        duration_seconds={
            k: sum(v["durations"][k] or 0 for v in cases) / 1e9
            for k in cases[0]["durations"]
        },
    )
    save(base / "freeze.json", q.old.dump(seal))
    return q.verify(RES)


if __name__ == "__main__":
    print(seal())
