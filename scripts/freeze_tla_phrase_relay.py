"""Collect the unchanged contextual-gloss-only Qwen relay on the new phrase panels."""

import argparse
import base64
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, process_time
from zipfile import ZipFile

import requests
from ilm.tla_contextual_reader import Reader
from scripts import freeze_tla_glossary as primary
from scripts import write_tla_cue_relay as original
from scripts import write_tla_glossary as writer
from scripts.etym import tla_phrase_translation_data as data

ROOT = data.ROOT
BASE = data.PUBLIC.parent
NATIVE = BASE / "tla_phrase_translation"
PUBLIC = BASE / "tla_phrase_relay"
WORK = ROOT / "artifacts/tla_phrase_relay"
ASSESS = BASE / "tla_phrase_assessment/reservation.json"
PROTOCOL = ROOT / "references/tla_phrase_relay_protocol.md"
PINS = {
    data.RECEIPT: "10c1f8ad74ec8c10029d66bec8c6c35358dde12caf49b104393d732a9eac1a4d",
    ASSESS: "8f616e411fbb09edf5c31847367fde725c77fab685e5f427c559493378f37a63",
    PROTOCOL: "67a9c1b43e586a1b8844342c6ed0ce24977d535527496166c8f4c62480062ce8",
    Path(
        original.__file__
    ): "00166254039df2e30afeef4233db0649a0802fa1100808b3f786b9898f6d9edb",
    Path(
        writer.__file__
    ): "1165ec11c825407ba64adc0e6dc468ae0d69b60627de37ec1f8eb30d15e593e7",
    writer.MODEL / "fit.json": writer.FIT_SHA,
    writer.MODEL
    / "reader.json.gz": "472d8c70693bb65c527b208eb2c560c196bd320e6df49e8835e2b5781288a9c2",
    ROOT
    / "ilm/tla_contextual_reader.py": "8dca556645db2a835990b254578b05bd8c03ebb7c1eedf24a0b38a920275c404",
    ROOT
    / "scripts/tla_lexical_cues.py": "a3cfa884bbbea0c34681925d2eac7dcb3dbee4da779d782c8cd62d58d58f789a",
}
load = primary.load
bound = primary.bound


def prepare(native_sha, *, frozen_plan=None):
    paths = PINS | {NATIVE / "freeze.json": native_sha}
    for p, h in paths.items():
        bound(p, h)
    frozen = load(NATIVE / "freeze.json")
    assert (
        frozen["bindings"].get(str(data.RECEIPT.relative_to(ROOT)))
        == PINS[data.RECEIPT]
    )
    primary.validate_files(NATIVE, frozen["files"])
    paths[Path(__file__)] = writer.file_hash(__file__)
    plan = dict(
        bindings={str(p.relative_to(ROOT)): h for p, h in paths.items()}, cases={}
    )
    reader = Reader.load(writer.MODEL) if frozen_plan is None else None
    images, calls = {}, {}
    assessor = load(ASSESS)
    for split in data.SPLITS:
        prefix = "" if split == "dev" else "test_"
        rows = load(NATIVE / (prefix + "emissions.json"))["cases"]
        assert [(r["id"], r["source"]) for r in rows] == [
            (r["id"], r["png_sha256"]) for r in data.roster(split)
        ]
        plan["cases"][split] = []
        for i, (q, expected) in enumerate(
            zip(data.panel_inputs(split), assessor["panel"][split], strict=True)
        ):
            assert q.id == expected
            h = writer.digest(q.png)
            member = f"{split}/{i:02}/relay.request.json"
            if reader is None:
                cues = frozen_plan["cases"][split][i]["cues"]
                body = original.remove_attachment(writer.payload(q.png, cues))
            else:
                cues, _, body = original.read_source(reader, q.png)
            assert "images" not in json.loads(body)["messages"][1]
            plan["cases"][split].append(
                dict(
                    id=q.id,
                    component=q.component,
                    source_png=h,
                    cues=cues,
                    request_member=member,
                    request_sha256=writer.digest(body),
                )
            )
            images[h] = q.png
            calls[member] = body
    plan["request_archive_sha256"] = writer.digest(original.archive(calls))
    return plan, images, calls


def measure(group, started, plan, images, calls, core):
    pending = [
        (s, r, k)
        for s, r, k in original.entries(plan)
        if not (WORK / k / "attempt.json").exists()
    ]
    if not pending:
        return
    start, cp = monotonic(), process_time()
    reader = Reader.load(writer.MODEL)
    reader_load = dict(
        cold_load_seconds=monotonic() - start, cold_load_cpu_seconds=process_time() - cp
    )
    pid = os.getpid()
    session_path = WORK / f"service-{pid}.json"
    start_path = session_path.with_suffix(".start")
    writer.immutable(
        start_path,
        writer.compact(
            dict(
                pid=pid,
                cold_reader=reader_load,
                cpu_affinity=sorted(os.sched_getaffinity(0)),
            )
        ),
    )
    server_start = monotonic()
    with writer.private_server(core, WORK / "runtime") as (url, version):
        server_ready = monotonic()
        for s, r, k in pending:
            start, cp = monotonic(), process_time()
            cues, _, body = original.read_source(reader, images[r["source_png"]])
            timing = dict(
                id=r["id"],
                split=s,
                session_pid=pid,
                seconds=monotonic() - start,
                cpu_seconds=process_time() - cp,
            )
            assert cues == r["cues"] and body == calls[r["request_member"]]
            # Persist the measurement paired with this call before marking transmission.
            measure_path = WORK / k / "reader.json"
            measure_path.parent.mkdir(parents=True, exist_ok=True)
            measure_path.write_bytes(writer.compact(timing))
            rec = writer.collect(WORK / k, url, body)
            print(k, rec["status"], flush=True)
        try:
            resident = requests.get(url + "/api/ps", timeout=10).json()["models"]
        except (ValueError, KeyError, requests.RequestException):
            resident = None
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=name,uuid,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        server_live = monotonic()
    cost = dict(
        pid=pid,
        completed=True,
        server_version=version,
        requests=len(pending),
        cold_reader=reader_load,
        server_seconds=monotonic() - server_start,
        server_admission_seconds=server_ready - server_start,
        ready_to_last_residency_seconds=server_live - server_ready,
        elapsed_seconds=monotonic() - started,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        gpu=gpu,
        resident=resident,
        cgroup={
            k: (group / k).read_text().strip()
            for k in (
                "cpu.max",
                "cpu.stat",
                "memory.max",
                "memory.peak",
                "memory.swap.max",
                "memory.swap.peak",
            )
        },
    )
    writer.immutable(session_path, writer.compact(cost))


def publish(plan, images, calls, core, assets):
    raw = {}
    costs = []
    projections = []
    cases = {s: [] for s in data.SPLITS}
    pictures = {s: {} for s in data.SPLITS}
    for s, r, k in original.entries(plan):
        request = calls[r["request_member"]]
        assert (WORK / k / "attempt.json").is_file()
        record = writer.collect(WORK / k, None, request)
        info, body, text, img = writer.output(record, core)
        info.update(
            request_member=r["request_member"],
            request_sha256=r["request_sha256"],
            http_member=k + ".http",
            utf8_member=k + ".utf8",
        )
        raw.update(
            {
                r["request_member"]: request,
                info["http_member"]: body,
                info["utf8_member"]: text,
            }
        )
        pictures[s].update(
            {
                r["source_png"] + ".png": images[r["source_png"]],
                info["png"] + ".png": img,
            }
        )
        cases[s].append(
            dict(
                id=r["id"],
                component=r["component"],
                source_png=r["source_png"],
                arms={"relay": info},
            )
        )
        t = load(WORK / k / "reader.json")
        assert (t["split"], t["id"]) == (s, r["id"])
        projections.append(t)
        metrics = original.metrics(info, len(request))
        costs.append(
            dict(
                id=r["id"],
                split=s,
                reader={j: t[j] for j in ("seconds", "cpu_seconds")},
                relay=metrics,
                warm_projection_plus_http_seconds=None
                if info["seconds"] is None
                else t["seconds"] + info["seconds"],
            )
        )
    for s in data.SPLITS:
        prefix = "" if s == "dev" else "test_"
        writer.immutable(
            PUBLIC / (prefix + "emissions.json"), writer.compact(dict(cases=cases[s]))
        )
        writer.immutable(
            PUBLIC / (prefix + "pixels.zip"), original.archive(pictures[s])
        )
    writer.immutable(PUBLIC / "raw.zip", original.archive(raw))
    sessions = []
    counts = Counter(t["session_pid"] for t in projections)
    for start in sorted(WORK.glob("service-*.start")):
        session = load(start)
        final = start.with_suffix(".json")
        if final.exists():
            session = load(final)
            assert session["requests"] == counts[session["pid"]]
        else:
            session.update(
                completed=False,
                requests=counts[session["pid"]],
                server_seconds=None,
                elapsed_seconds=None,
                resident=None,
                gpu=None,
                cgroup=None,
            )
        sessions.append(session)
    assert sum(s["requests"] for s in sessions) == 48
    cost = dict(
        pairs=costs,
        totals={"relay": original.totals(costs, "relay")},
        cpu_reader=dict(
            cold_load_seconds=sum(
                c["cold_reader"]["cold_load_seconds"] for c in sessions
            ),
            cold_load_cpu_seconds=sum(
                c["cold_reader"]["cold_load_cpu_seconds"] for c in sessions
            ),
            projection=projections,
        ),
        service=sessions,
    )
    writer.immutable(PUBLIC / "cost.json", writer.compact(cost))
    seal = dict(
        bindings=plan["bindings"],
        files={n: writer.file_hash(PUBLIC / n) for n in original.FILES},
        requests=len(costs),
        model=assets,
        stops=Counter(r["arms"]["relay"]["stop"] for rs in cases.values() for r in rs),
    )
    writer.immutable(PUBLIC / "freeze.json", writer.compact(seal))


def verify(plan, images, calls, core):
    seal = load(PUBLIC / "freeze.json")
    assert seal["bindings"] == plan["bindings"] and seal["requests"] == len(calls) == 48
    primary.validate_files(PUBLIC, seal["files"])
    assert seal["files"]["requests.zip"] == plan["request_archive_sha256"]
    cost = load(PUBLIC / "cost.json")
    by_id = {r["id"]: r for r in cost["pairs"]}
    stops = Counter()
    with ZipFile(PUBLIC / "raw.zip") as raw:
        assert len(raw.namelist()) == len(set(raw.namelist())) == 3 * 48
        for s in data.SPLITS:
            prefix = "" if s == "dev" else "test_"
            emitted = load(PUBLIC / (prefix + "emissions.json"))["cases"]
            with ZipFile(PUBLIC / (prefix + "pixels.zip")) as pixels:
                for r, out in zip(plan["cases"][s], emitted, strict=True):
                    assert all(
                        out[k] == r[k] for k in ("id", "component", "source_png")
                    )
                    a = out["arms"]["relay"]
                    req = raw.read(a["request_member"])
                    assert (
                        req == calls[r["request_member"]]
                        and writer.digest(req)
                        == r["request_sha256"]
                        == a["request_sha256"]
                    )
                    stored = {k: a[k] for k in ("http", "status", "seconds", "error")}
                    http = raw.read(a["http_member"])
                    stored["body64"] = base64.b64encode(http).decode()
                    checked, _, text, img = writer.output(stored, core)
                    assert all(a[k] == v for k, v in checked.items())
                    assert text == raw.read(a["utf8_member"]) and img == pixels.read(
                        a["png"] + ".png"
                    )
                    assert images[r["source_png"]] == pixels.read(
                        r["source_png"] + ".png"
                    )
                    assert by_id[r["id"]]["relay"] == original.metrics(a, len(req))
                    stops[a["stop"]] += 1
    assert seal["stops"] == stops
    return writer.file_hash(PUBLIC / "freeze.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "run", "verify"))
    p.add_argument("--native-sha256", required=True)
    p.add_argument("--plan-sha256")
    args = p.parse_args()
    started = monotonic()
    frozen_plan = None
    if args.mode == "run":
        bound(PUBLIC / "plan.json", args.plan_sha256)
        frozen_plan = load(PUBLIC / "plan.json")
    plan, images, calls = prepare(args.native_sha256, frozen_plan=frozen_plan)
    packed = writer.compact(plan)
    if args.mode == "plan":
        writer.immutable(PUBLIC / "requests.zip", original.archive(calls))
        writer.immutable(PUBLIC / "plan.json", packed)
        print(writer.digest(packed))
        return
    bound(PUBLIC / "plan.json", args.plan_sha256)
    bound(PUBLIC / "requests.zip", plan["request_archive_sha256"])
    assert packed == (PUBLIC / "plan.json").read_bytes()
    core = writer.runtime()
    if args.mode == "run" and not (PUBLIC / "freeze.json").exists():
        group = primary.cgroup()
        WORK.mkdir(exist_ok=True, parents=True)
        with (WORK / "owner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assets = writer.software(core)
            measure(group, started, plan, images, calls, core)
            publish(plan, images, calls, core, assets)
    print(verify(plan, images, calls, core))


if __name__ == "__main__":
    main()
