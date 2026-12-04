"""Run the sealed topic panel once or verify its original wire records offline."""

import argparse
import base64
import fcntl
import json
import os
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from scripts import reserve_hyz_topic_qwen as panel

prev = panel.previous
wire = panel.wire
PUBLIC = panel.PUBLIC
WORK = panel.WORK
REQUESTS_SHA = "6cf9e03390d10cc7927fe1aa3eca1b2ba401eeb969844b1c92617c03f9edfc63"


def parse_choice(text, stop):
    code = text.strip()
    if stop != "eos":
        return None, stop
    if code in panel.CODES:
        return code, "valid"
    if code == "unavailable":
        return None, "abstain"
    return None, "invalid"


def material(native_path, native_sha):
    prev.service.bound(native_path, native_sha)
    prev.service.bound(PUBLIC / "requests.json", REQUESTS_SHA)
    requests = prev.service.load(PUBLIC / "requests.json")
    prev.service.bound(PUBLIC / "requests.zip", requests["requests_sha256"])
    prev.service.bound(PUBLIC / "reservation.json", requests["reservation_sha256"])
    reservation = prev.service.load(PUBLIC / "reservation.json")
    for name, sha in reservation["bindings"].items():
        prev.service.bound(panel.ROOT / name, sha)
    with ZipFile(PUBLIC / "requests.zip") as z:
        bodies = [z.read(f"{i:03d}.request.json") for i in range(1, 46)]
    wire.require(
        len(reservation["cases"]) == len(requests["members"]) == len(bodies),
        "Incomplete topic requests",
    )
    for i, (row, body) in enumerate(zip(reservation["cases"], bodies, strict=True), 1):
        sha = wire.digest(body)
        wire.require(
            sha
            == requests["members"][f"{i:03d}.request.json"]
            == row["request_sha256"],
            "Wrong request bytes",
        )
        img = base64.b64decode(
            json.loads(body)["messages"][1]["images"][0], validate=True
        )
        wire.require(
            wire.digest(img) == row["source"] and body == panel.request(img),
            "Prompt or picture differs",
        )
    paths = (
        PUBLIC / "requests.zip",
        PUBLIC / "requests.json",
        PUBLIC / "reservation.json",
        native_path,
        Path(__file__).resolve(),
    )
    return (
        reservation["cases"],
        bodies,
        {str(p.resolve().relative_to(panel.ROOT)): wire.file_hash(p) for p in paths},
    )


def collect(rows, bodies, core):
    group = prev.service.cgroup()
    timing = WORK / "service.json"
    if timing.exists():
        return
    software = wire.software(core)
    start = monotonic()
    obs = []
    with wire.private_server(core, WORK / "runtime") as (url, version):
        ready = monotonic()
        for i, (row, body) in enumerate(zip(rows, bodies, strict=True), 1):
            call = wire.collect(WORK / f"{i:03d}", url, body, post=prev.post_once)
            obs.append(
                dict(
                    id=row["id"],
                    seconds=monotonic() - start,
                    model_vram_bytes=prev.observation(url),
                )
            )
            print(i, call["status"], flush=True)
    elapsed = monotonic() - start
    loaded = [r["seconds"] for r in obs if r["model_vram_bytes"]]
    timing_data = dict(
        software=software,
        version=version,
        server_seconds=elapsed,
        launch_to_ready_seconds=ready - start,
        first_to_last_positive_observation_seconds=max(loaded) - min(loaded)
        if loaded
        else None,
        residency=obs,
        affinity=sorted(os.sched_getaffinity(0)),
        cgroup={
            k: (group / k).read_text().strip()
            for k in (
                "memory.max",
                "memory.peak",
                "memory.swap.max",
                "memory.swap.peak",
                "cpu.max",
                "cpu.stat",
            )
        },
    )
    wire.immutable(timing, wire.compact(timing_data))


def released_row(row, index, body, record, core):
    a, raw = prev.parse(record, core)
    text = a["text"].encode()
    choice, status = parse_choice(a["text"], a["stop"])
    req = f"{index:03d}.request.json"
    http = f"{index:03d}.http"
    utf = f"{index:03d}.utf8"
    info = dict(
        row,
        **a,
        predicted=choice,
        parse_status=status,
        request_member=req,
        http_member=http,
        utf8_member=utf,
        http_sha256=wire.digest(raw),
        utf8_sha256=wire.digest(text),
    )
    return info, {http: raw, utf: text}


def release(rows, bodies, bindings, core):
    answers = []
    assets = {}
    costs = []
    for i, (r, body) in enumerate(zip(rows, bodies, strict=True), 1):
        folder = WORK / f"{i:03d}"
        wire.require((folder / "attempt.json").is_file(), "Unattempted request")
        info, raw = released_row(r, i, body, wire.collect(folder, None, body), core)
        assets.update(raw)
        answers.append(info)
        costs.append(
            dict(
                id=r["id"],
                reader_id=r["reader_id"],
                **{k: info[k] for k in prev.METRICS},
            )
        )
    wire.immutable(PUBLIC / "responses.json", wire.compact(dict(cases=answers)))
    wire.immutable(PUBLIC / "raw.zip", core.archive(assets))
    wire.immutable(
        PUBLIC / "cost.json",
        wire.compact(
            dict(
                cases=costs,
                all=prev.totals(costs),
                excluding_first_request=prev.totals(costs[1:]),
                resources=prev.service.load(WORK / "service.json"),
            )
        ),
    )
    files = {
        n: wire.file_hash(PUBLIC / n)
        for n in ("responses.json", "raw.zip", "cost.json")
    }
    wire.immutable(
        PUBLIC / "freeze.json",
        wire.compact(
            dict(
                bindings=bindings,
                files=files,
                n=len(rows),
                credit="KLOBIP OBIMD rubbing crops, CC BY 4.0; responses generated by Qwen3-VL.",
            )
        ),
    )


def verify(rows, bodies, bindings, core):
    freeze = prev.service.load(PUBLIC / "freeze.json")
    wire.require(
        freeze["bindings"] == bindings
        and freeze["n"] == 45
        and set(freeze["files"]) == {"responses.json", "raw.zip", "cost.json"},
        "Different release",
    )
    prev.service.validate_files(PUBLIC, freeze["files"])
    infos = prev.service.load(PUBLIC / "responses.json")["cases"]
    costs = prev.service.load(PUBLIC / "cost.json")
    with ZipFile(PUBLIC / "raw.zip") as archive:
        wire.require(len(archive.infolist()) == 2 * len(rows), "Incomplete archive")
        for i, (r, body, info, cost) in enumerate(
            zip(rows, bodies, infos, costs["cases"], strict=True), 1
        ):
            raw = archive.read(info["http_member"])
            rec = dict(
                body64=base64.b64encode(raw),
                status=info["status"],
                error=info["error"],
                seconds=cost["http_seconds"],
                http=info["http_status"],
            )
            restored, assets = released_row(r, i, body, rec, core)
            wire.require(
                restored == info
                and all(archive.read(k) == v for k, v in assets.items()),
                "Raw response or parse mismatch",
            )
            wire.require(
                cost
                == dict(
                    id=r["id"],
                    reader_id=r["reader_id"],
                    **{k: info[k] for k in prev.METRICS},
                ),
                "Cost mismatch",
            )
    for key, values in (
        ("all", costs["cases"]),
        ("excluding_first_request", costs["cases"][1:]),
    ):
        wire.require(costs[key] == prev.totals(values), "Cost total mismatch")
    return wire.file_hash(PUBLIC / "freeze.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "verify"))
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--native-sha", required=True)
    args = p.parse_args()
    rows, bodies, bindings = material(args.native, args.native_sha)
    core = wire.runtime()
    if args.mode == "run" and not (PUBLIC / "freeze.json").exists():
        WORK.mkdir(exist_ok=True, parents=True)
        with (WORK / "owner.lock").open("a") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not (PUBLIC / "freeze.json").exists():
                collect(rows, bodies, core)
                release(rows, bodies, bindings, core)
    print(verify(rows, bodies, bindings, core), flush=True)


if __name__ == "__main__":
    main()
