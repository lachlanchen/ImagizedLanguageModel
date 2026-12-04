"""Translate using the CPU Egyptian reader's cues as the sole source information for Qwen."""

import argparse
import base64
from collections import Counter
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import requests

from ilm.tla_contextual_reader import Reader
from scripts import (
    freeze_tla_glossary as primary,
    tla_lexical_cues,
    write_tla_glossary as w,
)

ROOT = w.ROOT
PUBLIC = primary.EVIDENCE / "tla_glossary_relay"
WORK = ROOT / "artifacts/tla_glossary_relay"
NATIVE_SHA = "53a80c6f9cad60e1b03eb787248e50f7165fe495a7a71258376c562958f9b38c"
FULL_SHA = "074ff5e6074349e98a032febe4a06bf38506a90da52adccc3ab97d20849fe2d0"
PROTOCOL = ROOT / "references/tla_glossary_relay_protocol.md"
ASSESS = ROOT / "references/tla_cue_only_assessment_protocol.md"
FILES = (
    "plan.json",
    "requests.zip",
    "emissions.json",
    "test_emissions.json",
    "pixels.zip",
    "test_pixels.zip",
    "raw.zip",
    "cost.json",
)
require = w.require


def archive(items):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, raw in sorted(items.items()):
            z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def remove_attachment(full):
    msg = json.loads(full)
    require(
        len(msg["messages"]) == 2 and len(msg["messages"][1]["images"]) == 1,
        "Expected one user image",
    )
    del msg["messages"][1]["images"]
    return w.compact(msg)


def read_source(reader, png):
    cues = tla_lexical_cues.project(reader, png, "context")
    pictured = w.payload(png, cues)
    return cues, pictured, remove_attachment(pictured)


def prepare():
    main = primary.PUBLIC
    primary.bound(main / "freeze.json", FULL_SHA)
    original = primary.load(main / "freeze.json")
    primary.validate_files(main, original["files"])
    primary.bound(
        PROTOCOL, "a1fd43d1d44cbaf5386f715a93815ddfbdc2f61cb740f7b87a924724433a91a4"
    )
    primary.bound(
        ASSESS, "d60fd90af0979261165080411dae619f0a85a16242e716aeb45b418e5496c93a"
    )
    cases, images = primary.sources(NATIVE_SHA)
    paths = [
        PROTOCOL,
        ASSESS,
        primary.GATE,
        primary.NATIVE / "freeze.json",
        main / "freeze.json",
        primary.PREP,
        main / "plan.json",
        w.MODEL / "fit.json",
        w.MODEL / "reader.json.gz",
        ROOT / "ilm/tla_contextual_reader.py",
        Path(tla_lexical_cues.__file__),
        Path(w.__file__),
        Path(primary.__file__),
        Path(__file__),
    ]
    pins = {str(p.relative_to(ROOT)): w.file_hash(p) for p in paths}
    plan = dict(bindings=pins, cases={})
    calls = {}
    started, cpu = monotonic(), process_time()
    reader = Reader.load(w.MODEL)
    read_seconds = monotonic() - started
    read_cpu = process_time() - cpu
    measurements = []
    with ZipFile(main / "raw.zip") as raw:
        for split in primary.SPLITS:
            plan["cases"][split] = []
            for i, row in enumerate(cases[split]):
                png = images[row["source"]]
                start, cpu = monotonic(), process_time()
                cues, pictured, body = read_source(reader, png)
                measurements.append(
                    dict(
                        id=row["id"],
                        split=split,
                        seconds=monotonic() - start,
                        cpu_seconds=process_time() - cpu,
                    )
                )
                old = f"{split}/{i:02d}/context.request.json"
                name = f"{split}/{i:02d}/relay"
                require(
                    cues == row["cues"]["context"] and pictured == raw.read(old),
                    "Original pictured request mismatch",
                )
                calls[name + ".request.json"] = body
                plan["cases"][split].append(
                    dict(
                        id=row["id"],
                        component=row["component"],
                        source_png=row["source"],
                        cues=cues,
                        request_member=name + ".request.json",
                        request_sha256=w.digest(body),
                        primary_request_member=old,
                        primary_request_sha256=w.digest(pictured),
                        primary_request_bytes=len(pictured),
                        request_bytes=len(body),
                    )
                )
    plan["request_archive_sha256"] = w.digest(archive(calls))
    return (
        plan,
        images,
        calls,
        dict(
            cold_load_seconds=read_seconds,
            cold_load_cpu_seconds=read_cpu,
            projection=measurements,
        ),
    )


def save_plan():
    plan, _, calls, _ = prepare()
    w.immutable(PUBLIC / "requests.zip", archive(calls))
    w.immutable(PUBLIC / "plan.json", w.compact(plan))
    return w.file_hash(PUBLIC / "plan.json")


def entries(plan):
    for split in primary.SPLITS:
        for row in plan["cases"][split]:
            yield split, row, row["request_member"].removesuffix(".request.json")


def metrics(response, nbytes):
    return dict(
        request_bytes=nbytes,
        http_seconds=response["seconds"],
        **response["token_counts"],
        **response["durations"],
    )


def totals(rows, which):
    values = [r[which] for r in rows]
    return {
        k: dict(
            sum=sum(v[k] for v in values if v[k] is not None),
            observed=sum(v[k] is not None for v in values),
        )
        for k in values[0]
    }


def article(plan, images, calls, core, software, costs):
    bodies = {}
    pixels = {s: {} for s in primary.SPLITS}
    result = {s: [] for s in primary.SPLITS}
    paired = []
    originals = {}
    for split in primary.SPLITS:
        pre = "" if split == "dev" else "test_"
        originals[split] = {
            r["id"]: r["arms"]["context"]
            for r in primary.load(primary.PUBLIC / (pre + "emissions.json"))["cases"]
        }
    for split, row, key in entries(plan):
        req = calls[row["request_member"]]
        require((WORK / key / "attempt.json").is_file(), "Unattempted relay request")
        record = w.collect(WORK / key, None, req)
        info, http, text, image = w.output(record, core)
        info.update(
            request_member=row["request_member"],
            request_sha256=w.digest(req),
            http_member=key + ".http",
            utf8_member=key + ".utf8",
        )
        bodies.update(
            {
                row["request_member"]: req,
                info["http_member"]: http,
                info["utf8_member"]: text,
            }
        )
        pixels[split].update(
            {
                row["source_png"] + ".png": images[row["source_png"]],
                info["png"] + ".png": image,
            }
        )
        result[split].append(
            dict(
                id=row["id"],
                component=row["component"],
                source_png=row["source_png"],
                arms={"relay": info},
            )
        )
        paired.append(
            dict(
                id=row["id"],
                split=split,
                relay=metrics(info, len(req)),
                pictured=metrics(
                    originals[split][row["id"]], row["primary_request_bytes"]
                ),
            )
        )
    for split in primary.SPLITS:
        pre = "" if split == "dev" else "test_"
        w.immutable(
            PUBLIC / (pre + "emissions.json"), w.compact(dict(cases=result[split]))
        )
        w.immutable(PUBLIC / (pre + "pixels.zip"), archive(pixels[split]))
    w.immutable(PUBLIC / "raw.zip", archive(bodies))
    w.immutable(
        PUBLIC / "cost.json",
        w.compact(
            dict(
                pairs=paired,
                totals={k: totals(paired, k) for k in ("relay", "pictured")},
                cpu_reader=costs,
                service=[primary.load(p) for p in sorted(WORK.glob("service-*.json"))],
                pictured_service=primary.load(primary.PUBLIC / "freeze.json")[
                    "resources"
                ],
            )
        ),
    )
    seal = dict(
        bindings=plan["bindings"],
        files={n: w.file_hash(PUBLIC / n) for n in FILES},
        model=software,
        stops=Counter(
            r["arms"]["relay"]["stop"] for rows in result.values() for r in rows
        ),
        requests=len(paired),
    )
    w.immutable(PUBLIC / "freeze.json", w.compact(seal))


def verify(plan_sha):
    primary.bound(PUBLIC / "plan.json", plan_sha)
    plan, images, calls, _ = prepare()
    require(primary.load(PUBLIC / "plan.json") == plan, "Reconstructed plan mismatch")
    seal = primary.load(PUBLIC / "freeze.json")
    require(
        seal["bindings"] == plan["bindings"]
        and set(seal["files"]) == set(FILES)
        and seal["requests"] == 32,
        "Incomplete relay seal",
    )
    primary.validate_files(PUBLIC, seal["files"])
    require(
        seal["files"]["requests.zip"] == plan["request_archive_sha256"],
        "Unexpected request archive",
    )
    core = w.runtime()
    stops = Counter()
    expected_cost = []
    with ZipFile(PUBLIC / "raw.zip") as raw:
        for split in primary.SPLITS:
            pre = "" if split == "dev" else "test_"
            rows = primary.load(PUBLIC / (pre + "emissions.json"))["cases"]
            original = primary.load(primary.PUBLIC / (pre + "emissions.json"))["cases"]
            expected_images = set()
            with ZipFile(PUBLIC / (pre + "pixels.zip")) as z:
                for row, p, v in zip(rows, plan["cases"][split], original, strict=True):
                    require(
                        all(row[k] == p[k] for k in ("id", "component", "source_png"))
                        and p["id"] == v["id"],
                        "Wrong source",
                    )
                    require(set(row["arms"]) == {"relay"}, "Wrong arm")
                    r = row["arms"]["relay"]
                    name = p["request_member"].removesuffix(".request.json")
                    require(
                        (r["request_member"], r["http_member"], r["utf8_member"])
                        == (p["request_member"], name + ".http", name + ".utf8"),
                        "Raw member mismatch",
                    )
                    req = raw.read(p["request_member"])
                    require(
                        req == calls[p["request_member"]]
                        and w.digest(req) == r["request_sha256"],
                        "Different Qwen request",
                    )
                    wire = {k: r[k] for k in ("status", "http", "seconds", "error")}
                    body = raw.read(r["http_member"])
                    wire["body64"] = base64.b64encode(body).decode()
                    info, _, text, image = w.output(wire, core)
                    require(
                        all(r[k] == v for k, v in info.items())
                        and text == raw.read(r["utf8_member"])
                        and image == z.read(r["png"] + ".png")
                        and images[p["source_png"]] == z.read(p["source_png"] + ".png"),
                        "Source/response image, text or metadata mismatch",
                    )
                    if r["status"] == "ok":
                        parsed = json.loads(body)
                        require(
                            r["http"] == 200
                            and parsed.get("done") is True
                            and isinstance(parsed["message"]["content"], str),
                            "Inconsistent success",
                        )
                    expected_images.update(
                        [r["png"] + ".png", p["source_png"] + ".png"]
                    )
                    stops[r["stop"]] += 1
                    expected_cost.append(
                        dict(
                            id=p["id"],
                            split=split,
                            relay=metrics(r, len(req)),
                            pictured=metrics(
                                v["arms"]["context"], p["primary_request_bytes"]
                            ),
                        )
                    )
                require(
                    expected_images == set(z.namelist())
                    and len(z.namelist()) == len(expected_images),
                    "Wrong PNG members",
                )
        require(len(raw.namelist()) == 96, "Wrong raw member count")
    cost = primary.load(PUBLIC / "cost.json")
    require(
        cost["pairs"] == expected_cost
        and cost["totals"]
        == {k: totals(expected_cost, k) for k in ("relay", "pictured")}
        and stops == seal["stops"],
        "Cost or stopping mismatch",
    )
    return w.file_hash(PUBLIC / "freeze.json")


def run(plan_sha):
    primary.bound(PUBLIC / "plan.json", plan_sha)
    if (PUBLIC / "freeze.json").exists():
        return verify(plan_sha)
    group = primary.cgroup()
    started = monotonic()
    plan, images, calls, costs = prepare()
    require(
        w.compact(plan) == (PUBLIC / "plan.json").read_bytes(),
        "Source/plan disagreement",
    )
    primary.bound(PUBLIC / "requests.zip", plan["request_archive_sha256"])
    core = w.runtime()
    assets = w.software(core)
    pending = [
        (row, key)
        for _, row, key in entries(plan)
        if not (WORK / key / "attempt.json").exists()
    ]
    if pending:
        with w.private_server(core, WORK / "runtime") as (url, version):
            for row, key in pending:
                record = w.collect(WORK / key, url, calls[row["request_member"]])
                print(key, record["status"], flush=True)
            try:
                resident = (
                    requests.get(url + "/api/ps", timeout=10).json().get("models", [])
                )
            except (ValueError, requests.RequestException):
                resident = None
            resource = dict(
                server_version=version,
                resident=resident,
                elapsed_seconds=monotonic() - started,
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                gpu=subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--id=0",
                        "--query-gpu=name,uuid,memory.total,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip(),
                requests=len(pending),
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
            w.immutable(WORK / f"service-{os.getpid()}.json", w.compact(resource))
    article(plan, images, calls, core, assets, costs)
    return verify(plan_sha)


def translate(args):
    primary.bound(w.MODEL / "fit.json", w.FIT_SHA)
    png = args.source.read_bytes()
    cues, _, body = read_source(Reader.load(w.MODEL), png)
    out = args.out_dir
    for name, data in (
        ("source.png", png),
        ("cues.json", w.compact(cues)),
        ("request.json", body),
    ):
        w.immutable(out / name, data)
    if args.plan_only:
        return
    core = w.runtime()
    assets = w.software(core)
    if (out / "attempt.json").exists():
        record = w.collect(out, None, body)
    else:
        with w.private_server(core, out / "service") as (url, version):
            w.immutable(
                out / "runtime.json", w.compact(dict(version=version, **assets))
            )
            record = w.collect(out, url, body)
    info, http, text, image = w.output(record, core)
    for name, data in (
        ("answer.png", image),
        ("answer.utf8", text),
        ("response.http", http),
        ("result.json", w.compact(info)),
    ):
        w.immutable(out / name, data)
    print(info["stop"], out / "answer.png")
    if info["stop"] == "failed":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    for name in ("run", "verify"):
        sub.add_parser(name).add_argument("--plan-sha256", required=True)
    cli = sub.add_parser("translate")
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.action == "translate":
        translate(args)
    elif args.action == "plan":
        print(save_plan())
    elif args.action == "verify":
        print(verify(args.plan_sha256))
    else:
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / "owner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(run(args.plan_sha256))


if __name__ == "__main__":
    main()
