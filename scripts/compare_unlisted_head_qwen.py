"""Collect sealed unlisted-head requests after clearance, or finalize the original journals offline."""

import argparse
import base64
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from zipfile import ZipFile

from scripts import compare_derivative_qwen as primary
from scripts import plan_unlisted_page_qwen as panel
from scripts import queue_derivative_gpu_serving as serving
from scripts.etym import affix_definition_data as data

wire, PUBLIC, ROOT = panel.wire, panel.PUBLIC, panel.ROOT
WORK = ROOT / "artifacts/unlisted_head_qwen"
NATIVE = PUBLIC.with_name("unlisted_head_writing")
AVAIL = panel.heads.source.PUBLIC / "availability.json"
AUDIT = PUBLIC.with_name("unlisted_head_assessment") / "requests.json"
PLAN_SHA = "a5e1079377156b053b7466b6478c2ad71c48f1b4fd3eaf101a766e03a9446d50"
AVAIL_SHA = "326b009f760d3e7fb8655831757efd63d881a61c20358bd58b496049767b5a8d"
AUDIT_SHA = "d07dd0b1cce821c52de08e5d8a3ad898d7fdf9ccee4542e76d239ce633808652"


def material(native_sha, serving_sha):
    plan = data.read(PUBLIC / "requests.json", PLAN_SHA)
    checks = data.read(AUDIT, AUDIT_SHA)
    availability = data.read(AVAIL, AVAIL_SHA)
    wire.require(
        availability["qualified"]
        and all(availability["counts"][s]["verified"] >= 16 for s in data.SPLITS),
        "Insufficient verified families",
    )
    wire.require(
        checks["plan_sha256"] == PLAN_SHA
        and checks["physical"] == plan["physical_count"]
        and plan["requests_sha256"] == data.sha(PUBLIC / "requests.zip"),
        "Detached wire plan",
    )
    required = {
        panel.heads.source.RESERVATION: panel.heads.source.RESERVATION_SHA256,
        panel.PAGES / "freeze.json": plan["pages_sha256"],
        AVAIL: AVAIL_SHA,
    }
    data.validate_release(
        NATIVE, native_sha, {"emissions.jsonl.gz", "pixels.zip"}, required
    )
    earlier = serving.pins()
    launched = json.loads((serving.WORK / "launched.json").read_bytes())
    ended = json.loads((serving.WORK / "exit.json").read_bytes())
    measurement = data.read(serving.PUBLIC / "result.json", serving_sha)
    wire.require(
        serving.previous.successful(ended)
        and ended["unit"] == serving.UNIT
        and ended["INVOCATION_ID"] == launched["invocation"]
        and ended["result_sha256"] == serving_sha,
        "Original GPU-serving invocation has not completed",
    )
    for k, v in earlier.items():
        wire.require(launched[k] == v, "Original serving source release changed")
    for name, pin in measurement["files"].items():
        wire.require(
            data.sha(serving.PUBLIC / name) == pin,
            "Changed original GPU measurement file",
        )
    paths = [
        PUBLIC / "requests.json",
        PUBLIC / "requests.zip",
        AUDIT,
        AVAIL,
        NATIVE / "freeze.json",
        serving.PUBLIC / "result.json",
        data.NATIVE / "freeze.json",
        data.QWEN / "freeze.json",
        data.QWEN / "unit.json",
        Path(__file__).resolve(),
        ROOT / "scripts/queue_unlisted_head_qwen.py",
        Path(primary.__file__),
        Path(primary.previous.__file__),
        ROOT / "scripts/observe_derivative_board_energy.py",
    ]
    pins = plan["bindings"] | panel.heads.bindings(paths)
    wire.require(
        all(data.sha(ROOT / p) == v for p, v in pins.items()),
        "Changed bound input or code",
    )
    with ZipFile(PUBLIC / "requests.zip") as z:
        requests = {
            r["physical_id"]: z.read(r["request_member"]) for r in plan["physical"]
        }
    wire.require(
        all(
            wire.digest(requests[r["physical_id"]]) == r["request_sha256"]
            for r in plan["physical"]
        ),
        "Changed physical request",
    )
    return plan, requests, pins


def collect(plan, requests, core):
    # Use the original, unchanged collector with an isolated module namespace
    # so its attempt, board-energy, and server journals all live in this study.
    spec = spec_from_file_location("unlisted_head_collection", primary.__file__)
    collector = module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.WORK = WORK
    split = {c["id"]: c["split"] for c in plan["cases"]}
    cases = [
        dict(id=f'{r["first_case"]}/{r["first_arm"]}', split=split[r["first_case"]])
        for r in plan["physical"]
    ]
    collector.collect(
        cases, [requests[r["physical_id"]] for r in plan["physical"]], core
    )


def logical_results(cases, physical):
    results = []
    for case in cases:
        arms = {}
        for arm, ptr in case["arms"].items():
            answer = physical[ptr["physical_id"]]
            wire.require(
                answer["request_sha256"] == ptr["request_sha256"],
                "Detached physical answer",
            )
            arms[arm] = dict(answer, **{k: ptr[k] for k in ("reused", "head_fallback")})
        if case["page_png"] is None:
            wire.require(
                arms["page"]["physical_id"] == arms["head"]["physical_id"]
                and arms["page"]["head_fallback"],
                "Missing page must use original head reply",
            )
        results.append(dict(case, arms=arms))
    return results


def finalize(plan, requests, pins, core):
    physical, costs, raw, images = {}, [], {}, {}
    for r in plan["physical"]:
        n = r["physical_id"]
        body = requests[n]
        prefix = f"{n:03d}"
        folder = WORK / prefix
        if (folder / "attempt.json").exists():
            record = wire.collect(folder, None, body)
        else:
            record = dict(
                body64="",
                status="unattempted",
                http=None,
                seconds=None,
                error="service_ended_before_attempt",
            )
        info, http = primary.previous.parse(record, core)
        answer, renderer, length = primary.display(info["text"], core)
        source = base64.b64decode(
            json.loads(body)["messages"][1]["images"][0], validate=True
        )
        png = wire.digest(answer)
        utf = info["text"].encode("utf8")
        images[png + ".png"] = answer
        images[wire.digest(source) + ".png"] = source
        raw[r["request_member"]] = body
        raw[prefix + ".utf8"] = utf
        raw[prefix + ".http"] = http
        physical[n] = dict(
            r,
            **info,
            png=png,
            renderer=renderer,
            length=length,
            utf8_member=prefix + ".utf8",
            utf8_sha256=wire.digest(utf),
            http_member=prefix + ".http",
            http_sha256=wire.digest(http),
        )
        costs.append(
            dict(
                physical_id=n,
                request_sha256=r["request_sha256"],
                status=info["status"],
                stop=info["stop"],
                **{k: info[k] for k in primary.previous.METRICS},
            )
        )
    results = logical_results(plan["cases"], physical)

    def optional(name):
        path = WORK / name
        return json.loads(path.read_bytes()) if path.exists() else None

    cost = dict(
        physical=costs,
        all=primary.previous.totals(costs),
        excluding_first_request=primary.previous.totals(costs[1:]),
        resources=optional("service.json"),
        board_energy=optional("board_energy.json"),
        launch=optional("started.json"),
    )
    for name, blob in (
        ("responses.json", wire.compact(dict(cases=results))),
        ("raw.zip", panel.heads.archive(raw)),
        ("pixels.zip", panel.heads.archive(images)),
        ("cost.json", wire.compact(cost)),
    ):
        wire.immutable(PUBLIC / name, blob)
    names = (
        "responses.json",
        "raw.zip",
        "pixels.zip",
        "cost.json",
        "requests.json",
        "requests.zip",
    )
    receipt = dict(
        bindings=pins,
        files={k: data.sha(PUBLIC / k) for k in names},
        enrolled=len(results),
        logical_answers=2 * len(results),
        physical_requests=len(costs),
        attempted=sum(c["status"] != "unattempted" for c in costs),
        credit="English Wiktionary contributors via Kaikki/Wiktextract; predicted base senses from Princeton WordNet 3.0. Generated responses by Qwen3-VL.",
    )
    wire.immutable(PUBLIC / "freeze.json", wire.compact(receipt))
    return data.sha(PUBLIC / "freeze.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "finalize"])
    p.add_argument("--native-sha", required=True)
    p.add_argument("--serving-sha", required=True)
    a = p.parse_args()
    plan, requests, pins = material(a.native_sha, a.serving_sha)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = WORK / "started.json"
        if a.mode == "run":
            from scripts import queue_unlisted_head_qwen as queue

            source = queue.sources()
            admission = json.loads((WORK / "launch.json").read_bytes())
            wire.require(
                all(admission.get(k) == v for k, v in source.items())
                and admission["invocation"] == os.environ.get("INVOCATION_ID")
                and admission["unit"] == queue.UNIT
                and (a.native_sha, a.serving_sha)
                == (source["native_sha256"], source["serving_sha256"]),
                "No matching authorized native exit and bounded service invocation",
            )
            group = primary.previous.service.cgroup()
            wire.require(
                not marker.exists(),
                "An invocation is already recorded; finalize its original attempts offline",
            )
            wire.require(
                bool(os.environ.get("INVOCATION_ID")), "Use the bounded service"
            )
            marker.write_text(
                json.dumps(
                    dict(
                        invocation=os.environ["INVOCATION_ID"],
                        plan_sha256=PLAN_SHA,
                        native_sha256=a.native_sha,
                        serving_sha256=a.serving_sha,
                        cgroup=str(group),
                    )
                )
                + "\n"
            )
            collect(plan, requests, wire.runtime())
        wire.require(marker.exists(), "No production invocation has started")
        launch = json.loads(marker.read_bytes())
        wire.require(
            launch["plan_sha256"] == PLAN_SHA
            and launch["native_sha256"] == a.native_sha
            and launch["serving_sha256"] == a.serving_sha,
            "Detached production invocation",
        )
        print(finalize(plan, requests, pins, wire.runtime()))


if __name__ == "__main__":
    main()
