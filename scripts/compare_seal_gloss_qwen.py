"""Reserve and release the fixed, JPEG-only Shuowen comparator on independent requests."""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
import fcntl
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import signal
from time import monotonic
from zipfile import ZipFile

from PIL import Image
import requests

from scripts import freeze_tla_glossary as service
from scripts import write_tla_glossary as wire
from scripts.etym import shuowen_codh_source as data

ROOT = data.ROOT
SOURCE = ROOT / "references/evidence/shuowen_seal_gloss_data"
PUBLIC = ROOT / "references/evidence/seal_gloss_qwen"
WORK = ROOT / "artifacts/seal_gloss_qwen"
FIT = ROOT / "models/seal_gloss_reader/fit.json"
PROTOCOL = ROOT / "references/seal_gloss_qwen_protocol.md"
PROTOCOL_PIN = "c9a3d57854487086a1576f21e460f0b76fd298b5c3417cb822e2359b79ee795a"
SPLITS = ("dev", "test")
SYSTEM = "圖中是《說文解字》的一個篆文字頭。請照錄許慎對這個字的說解開頭，只答一至四個漢字加「也」，使用原文，不加標點、引號、字頭或其他說明。"
OPTIONS = dict(
    temperature=0, seed=20261212, num_ctx=32768, num_predict=256, num_thread=2
)
NAMES = ("plan.json", "responses.json", "raw.zip", "cost.json")
METRICS = (
    "http_seconds",
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "eval_duration",
    "prompt_eval_count",
    "eval_count",
)


def pick(split, rows):
    def rank(row):
        return wire.digest(
            ("seal-gloss-qwen-v1|" + split + "|" + row["id"]).encode()
        ), row["id"]

    ids = [r["id"] for r in rows]
    wire.require(len(ids) == len(set(ids)), "Duplicate source ID")
    selected = []
    seen = set()
    for row in sorted(rows, key=rank):
        wire.require(
            row["group"] == row["family"]
            and row["split"] == split
            and row["id"] == row["member"],
            "Invalid source address",
        )
        if row["family"] not in seen:
            seen.add(row["family"])
            selected.append(
                dict(
                    split=split,
                    id=row["id"],
                    source=row["source"],
                    group=row["family"],
                    rank_sha256=rank(row)[0],
                )
            )
            if len(seen) == 24:
                break
    return selected


def request(jpeg):
    with Image.open(BytesIO(jpeg)) as im:
        wire.require(im.format == "JPEG", "Expected an original CODH JPEG")
        im.verify()
    return wire.compact(
        dict(
            model=wire.TAG,
            stream=False,
            keep_alive="15m",
            options=OPTIONS,
            messages=[
                dict(role="system", content=SYSTEM),
                dict(
                    role="user",
                    content="",
                    images=[base64.b64encode(jpeg).decode("ascii")],
                ),
            ],
        )
    )


def reservation(sha):
    prep = SOURCE / "preparation.json"
    service.bound(PROTOCOL, PROTOCOL_PIN)
    service.bound(prep, sha)
    meta = service.load(prep)
    pins = {
        str(p.relative_to(ROOT)): wire.file_hash(p)
        for p in (PROTOCOL, prep, data.RECEIPT)
    }
    cases = []
    for split in SPLITS:
        path = SOURCE / (split + ".sources.jsonl.gz")
        service.bound(path, meta["files"][path.name])
        pins[str(path.relative_to(ROOT))] = meta["files"][path.name]
        with gzip.open(path, "rb") as f:
            cases.extend(pick(split, list(map(json.loads, f))))
    wire.require(len({r["group"] for r in cases}) == len(cases), "Cross-split family")
    with data.crop_archive() as load:
        for row in cases:
            jpg = load(row["id"])
            wire.require(wire.digest(jpg) == row["source"], "Source JPEG differs")
            row["request_sha256"] = wire.digest(request(jpg))
    return dict(
        bindings=pins,
        model=wire.TAG,
        manifest_sha256=wire.MANIFEST_SHA,
        options=OPTIONS,
        system=SYSTEM,
        cases=cases,
    )


def plan_for(prep_sha, fit_sha):
    selection = reservation(prep_sha)
    path = PUBLIC / "reservation.json"
    wire.require(
        path.read_bytes() == wire.compact(selection),
        "Different frozen source reservation",
    )
    service.bound(FIT, fit_sha)
    fit = service.load(FIT)
    service.validate_files(FIT.parent, fit["files"])
    # Content-bind the terminal fit; the model, its decisions and labels do not enter Qwen requests.
    pins = dict(selection["bindings"])
    for p in (path, FIT, Path(__file__), Path(wire.__file__), Path(service.__file__)):
        pins[str(p.resolve().relative_to(ROOT))] = wire.file_hash(p)
    with data.crop_archive() as load:
        bodies = [request(load(row["id"])) for row in selection["cases"]]
    for row, body in zip(selection["cases"], bodies, strict=True):
        wire.require(
            wire.digest(body) == row["request_sha256"], "Different request bytes"
        )
    return dict(selection, bindings=pins, native_fit_files=fit["files"]), bodies


@contextmanager
def post_once(url, **kwargs):
    def expired(signum, frame):
        raise requests.Timeout("120-second request deadline")

    kwargs["timeout"] = (10, 120)
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 120)
    try:
        with requests.post(url, **kwargs) as response:
            yield response
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def observation(url):
    try:
        result = requests.get(url + "/api/ps", timeout=5)
        result.raise_for_status()
        records = result.json()["models"]
        return next(
            (r["size_vram"] for r in records if r.get("digest") == wire.MANIFEST_SHA), 0
        )
    except (requests.RequestException, KeyError, ValueError):
        return None


def totals(rows):
    return {
        k: {
            "sum": sum(r[k] for r in rows if r[k] is not None),
            "observed": sum(r[k] is not None for r in rows),
        }
        for k in METRICS
    }


def run(plan, bodies, core):
    group = service.cgroup()
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources_path = WORK / "service.json"
        if resources_path.exists():
            return service.load(resources_path)
        software = wire.software(core)
        started = monotonic()
        observations = []
        # A deliberate single service. Previously attempted requests can only be read back.
        with wire.private_server(core, WORK / "runtime") as (url, version):
            ready = monotonic()
            for n, body in enumerate(bodies, 1):
                row = plan["cases"][n - 1]
                rec = wire.collect(WORK / f"{n:03d}", url, body, post=post_once)
                observations.append(
                    dict(
                        id=row["id"],
                        seconds=monotonic() - started,
                        model_vram_bytes=observation(url),
                    )
                )
                print(n, row["split"], rec["status"], flush=True)
        stopped = monotonic()
        positive = [r["seconds"] for r in observations if r["model_vram_bytes"]]
        resources = dict(
            software=software,
            version=version,
            server_seconds=stopped - started,
            launch_to_ready_seconds=ready - started,
            model_residency_observations=observations,
            first_to_last_positive_observation_seconds=(max(positive) - min(positive))
            if positive
            else None,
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
        wire.immutable(resources_path, wire.compact(resources))
        return resources


def parse(rec, core):
    raw = base64.b64decode(rec["body64"], validate=True)
    fields = core.raw_fields(raw)
    stop = (
        {"stop": "eos", "length": "cap"}.get(fields["done_reason"], "failed")
        if rec["status"] == "ok"
        else "failed"
    )
    return dict(
        text=fields["text"],
        stop=stop,
        status=rec["status"],
        http_status=rec["http"],
        error=rec["error"],
        http_seconds=rec["seconds"],
        done_reason=fields["done_reason"],
        **fields["durations"],
        **fields["token_counts"],
    ), raw


def release(plan, bodies, resources, core):
    cases = []
    raw = {}
    costs = []
    for n, (row, body) in enumerate(zip(plan["cases"], bodies, strict=True), 1):
        folder = WORK / f"{n:03d}"
        wire.require((folder / "attempt.json").exists(), "Missing attempted request")
        rec = wire.collect(folder, None, body)
        answer, http = parse(rec, core)
        members = {
            k: f"{n:03d}.{ext}"
            for k, ext in (
                ("request_member", "request.json"),
                ("utf8_member", "utf8"),
                ("http_member", "http"),
            )
        }
        utf8 = answer["text"].encode()
        raw.update(
            {
                members["request_member"]: body,
                members["http_member"]: http,
                members["utf8_member"]: utf8,
            }
        )
        cases.append(
            dict(
                row,
                **answer,
                **members,
                utf8_sha256=wire.digest(utf8),
                http_sha256=wire.digest(http),
            )
        )
        costs.append(
            dict(id=row["id"], split=row["split"], **{k: answer[k] for k in METRICS})
        )
    wire.immutable(PUBLIC / "responses.json", wire.compact(dict(cases=cases)))
    wire.immutable(PUBLIC / "raw.zip", core.archive(raw))
    wire.immutable(
        PUBLIC / "cost.json",
        wire.compact(
            dict(
                cases=costs,
                totals=dict(
                    all=totals(costs), excluding_first_request=totals(costs[1:])
                ),
                resources=resources,
            )
        ),
    )
    seal = dict(
        bindings=plan["bindings"],
        files={n: wire.file_hash(PUBLIC / n) for n in NAMES},
        counts=dict(Counter(r["split"] for r in cases)),
        stops=dict(Counter(r["stop"] for r in cases)),
        credit="CODH/DHII and NIJL / Kyoto University photographic seal crops, CC BY-SA 4.0; outputs generated by Qwen3-VL",
    )
    wire.immutable(PUBLIC / "freeze.json", wire.compact(seal))


def verify(plan, bodies, core):
    seal = service.load(PUBLIC / "freeze.json")
    service.validate_files(PUBLIC, seal["files"])
    wire.require(
        set(seal["files"]) == set(NAMES) and seal["bindings"] == plan["bindings"],
        "Incomplete or different release",
    )
    costs = service.load(PUBLIC / "cost.json")
    with ZipFile(PUBLIC / "raw.zip") as bank:
        for row, body, a, c in zip(
            plan["cases"],
            bodies,
            service.load(PUBLIC / "responses.json")["cases"],
            costs["cases"],
            strict=True,
        ):
            wire.require(
                all(row[k] == a[k] for k in row)
                and c["id"] == a["id"]
                and all(c[k] == a[k] for k in METRICS),
                "Release address or cost differs",
            )
            req = bank.read(a["request_member"])
            raw = bank.read(a["http_member"])
            answer = bank.read(a["utf8_member"])
            fields, _ = parse(
                dict(
                    body64=base64.b64encode(raw),
                    seconds=c["http_seconds"],
                    status=a["status"],
                    http=a["http_status"],
                    error=a["error"],
                ),
                core,
            )
            wire.require(
                req == body
                and wire.digest(raw) == a["http_sha256"]
                and wire.digest(answer) == a["utf8_sha256"]
                and fields["text"].encode() == answer
                and all(fields[k] == a[k] for k in fields),
                "Raw reply mismatch",
            )
    wire.require(
        costs["totals"]
        == dict(
            all=totals(costs["cases"]),
            excluding_first_request=totals(costs["cases"][1:]),
        ),
        "Cost totals differ",
    )
    return wire.file_hash(PUBLIC / "freeze.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reserve", "plan", "run", "verify"))
    parser.add_argument("--prep-sha", required=True)
    parser.add_argument("--fit-sha")
    args = parser.parse_args()
    if args.mode == "reserve":
        wire.immutable(
            PUBLIC / "reservation.json", wire.compact(reservation(args.prep_sha))
        )
        print(wire.file_hash(PUBLIC / "reservation.json"))
        return
    if not args.fit_sha:
        parser.error("This mode requires --fit-sha")
    plan, bodies = plan_for(args.prep_sha, args.fit_sha)
    if args.mode == "plan":
        wire.immutable(PUBLIC / "plan.json", wire.compact(plan))
        print(wire.file_hash(PUBLIC / "plan.json"))
        return
    wire.require(
        (PUBLIC / "plan.json").read_bytes() == wire.compact(plan),
        "Changed terminal request plan",
    )
    core = wire.runtime()
    if args.mode == "run" and not (PUBLIC / "freeze.json").exists():
        release(plan, bodies, run(plan, bodies, core), core)
    print(verify(plan, bodies, core))


if __name__ == "__main__":
    main()
