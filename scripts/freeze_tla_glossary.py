"""Collect or verify the registered 32-source, four-condition glossary translation release."""

import argparse
import base64
from collections import Counter
import fcntl
import gzip
import json
import os
import subprocess
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import requests

from scripts import write_tla_glossary as writer

ROOT = writer.ROOT
EVIDENCE = ROOT / "references/evidence"
NATIVE = EVIDENCE / "tla_lexical_cue_release"
PUBLIC = EVIDENCE / "tla_glossary_translation"
WORK = ROOT / "artifacts/tla_glossary_translation"
PREP = EVIDENCE / "tla_glossary_translation_data/preparation.json"
PREP_SHA = "50abeeb4d3af7043cdb97671475fc079c3ce1ee7df93378505794a31f58abeef"
ASSESSMENT = ROOT / "references/tla_glossary_assessment_protocol.md"
GATE = EVIDENCE / "tla_glossary_assessment/reservation.json"
GATE_SHA = "b849c69aa0a5cadb4c19893c79e24b006f914121665eafa524b17d7633000515"
SPLITS = ("dev", "test")
NAMES = (
    "plan.json",
    "emissions.json",
    "pixels.zip",
    "test_emissions.json",
    "test_pixels.zip",
    "raw.zip",
)
require = writer.require


def load(path):
    return json.loads(path.read_bytes())


def bound(path, wanted):
    require(writer.file_hash(path) == wanted, f"Changed input: {path}")


def validate_files(folder, mapping):
    for name, pin in mapping.items():
        require(name == Path(name).name, "Invalid archive filename")
        bound(folder / name, pin)


def sources(native_sha):
    seal_path = NATIVE / "freeze.json"
    bound(seal_path, native_sha)
    seal = load(seal_path)
    require(seal["passed"] is True, "Source coverage gate closed")
    validate_files(NATIVE, seal["files"])
    for name, pin in seal["bindings"].items():
        bound(ROOT / name, pin)
    require(
        seal["bindings"].get(str(PREP.relative_to(ROOT))) == PREP_SHA,
        "Missing authenticated source preparation",
    )
    bound(PREP, PREP_SHA)
    bound(
        ASSESSMENT, "8d7d27976cc10fc32c19b748c2d985b9817df70ce8cb4ad1e9579b8106bebc54"
    )
    bound(
        writer.PROTOCOL,
        "f36e9dcca4d263cc1d16f78afdd0301bb6b15bfb3a8aa4c90c0947439b22ca77",
    )
    plan = load(NATIVE / "plan.json")
    require(
        plan["passed"] is True and set(plan["cases"]) == set(SPLITS),
        "Invalid source plan",
    )
    images = {}
    for split in SPLITS:
        prefix = "" if split == "dev" else "test_"
        rows = plan["cases"][split]
        require(
            len(rows)
            == len({r["id"] for r in rows})
            == len({r["component"] for r in rows})
            == 16,
            "Incomplete component panel",
        )
        with gzip.open(NATIVE / (split + ".cues.jsonl.gz"), "rt") as stream:
            by_id = {r["id"]: r for r in map(json.loads, stream)}
        selectors = load(NATIVE / (prefix + "emissions.json"))["cases"]
        with ZipFile(NATIVE / (prefix + "pixels.zip")) as z:
            for i, (row, selector) in enumerate(zip(rows, selectors, strict=True)):
                donor = rows[(i + 1) % len(rows)]
                evidence = by_id[row["id"]]
                own = {k: evidence[k] for k in ("context", "focal")}
                require(
                    row["split"] == split
                    and row["donor_id"] == donor["id"]
                    and own["context"] != own["focal"],
                    "Incorrect enrolled source or donor",
                )
                require(
                    row["cues"]
                    == dict(**own, exchanged=by_id[donor["id"]]["context"], none=[]),
                    "Changed cue list",
                )
                require(
                    all(
                        row[k] == selector[k] == evidence[k]
                        for k in ("id", "component", "source")
                    ),
                    "Source address mismatch",
                )
                raw = z.read(row["source"] + ".png")
                require(writer.digest(raw) == row["source"], "Changed source PNG")
                images[row["source"]] = raw
    bound(GATE, GATE_SHA)
    gate = load(GATE)
    require(
        gate["qualified"] is True
        and gate["preparation_sha256"] == PREP_SHA
        and gate["protocol_sha256"] == writer.file_hash(ASSESSMENT)
        and gate["census_sha256"] == seal["files"]["census.json"],
        "Independent reservation differs from source release",
    )
    for name, pin in gate["cue_files"].items():
        require(seal["files"].get(name) == pin, "Independent cue census differs")
    for split in SPLITS:
        for case, reserved in zip(
            plan["cases"][split], gate["cases"][split], strict=True
        ):
            require(
                case == {k: reserved[k] for k in case},
                "Independent panel or cues differ",
            )
    return plan["cases"], images


def jobs(cases, images):
    for split in SPLITS:
        for i, row in enumerate(cases[split]):
            rotation = i % 4
            for arm in writer.ARMS[rotation:] + writer.ARMS[:rotation]:
                name = f"{split}/{i:02d}/{arm}"
                body = writer.payload(images[row["source"]], row["cues"][arm])
                yield split, row, arm, name, body


def cgroup():
    rel = Path("/proc/self/cgroup").read_text().strip().split("0::")[-1]
    group = Path("/sys/fs/cgroup") / rel.lstrip("/")
    quota, period = (group / "cpu.max").read_text().split()
    memory = (group / "memory.max").read_text().strip()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and len(os.sched_getaffinity(0)) <= 2
        and quota != "max"
        and int(quota) <= 2 * int(period)
        and memory != "max"
        and int(memory) <= 14 * 2**30
        and (group / "memory.swap.max").read_text().strip() == "0",
        "Requires GPU0, <=2 pinned CPUs, <=14 GiB host and zero swap",
    )
    return group


def make_plan(cases, images, pins, model):
    calls = [
        dict(
            split=s,
            id=row["id"],
            arm=a,
            request_member=n + ".request.json",
            request_sha256=writer.digest(body),
        )
        for s, row, a, n, body in jobs(cases, images)
    ]
    return dict(
        bindings=pins,
        model=model,
        system=writer.SYSTEM,
        user_prefix=writer.PREFIX,
        options=writer.OPTIONS,
        cases=cases,
        calls=calls,
    )


def publish(cases, images, core, plan, resources):
    bodies = {}
    all_results = {s: [] for s in SPLITS}
    all_images = {s: {} for s in SPLITS}
    for split, row, arm, name, body in jobs(cases, images):
        folder = WORK / name
        require(
            (folder / "attempt.json").is_file(),
            "Unattempted request in terminal release",
        )
        wire = writer.collect(folder, None, body)
        info, http, text, reply = writer.output(wire, core)
        req, resp, utf = name + ".request.json", name + ".http", name + ".utf8"
        bodies.update({req: body, resp: http, utf: text})
        info.update(
            request_member=req,
            http_member=resp,
            utf8_member=utf,
            request_sha256=writer.digest(body),
            donor_id=row["donor_id"] if arm == "exchanged" else None,
        )
        rows = all_results[split]
        if not rows or rows[-1]["id"] != row["id"]:
            rows.append(
                dict(
                    id=row["id"],
                    component=row["component"],
                    source_png=row["source"],
                    arms={},
                )
            )
        rows[-1]["arms"][arm] = info
        all_images[split].update(
            {row["source"] + ".png": images[row["source"]], info["png"] + ".png": reply}
        )
    rows = [
        a for split in SPLITS for r in all_results[split] for a in r["arms"].values()
    ]
    for split in SPLITS:
        prefix = "" if split == "dev" else "test_"
        writer.immutable(
            PUBLIC / (prefix + "emissions.json"),
            writer.compact(dict(cases=all_results[split])),
        )
        writer.immutable(
            PUBLIC / (prefix + "pixels.zip"), core.archive(all_images[split])
        )
    writer.immutable(PUBLIC / "raw.zip", core.archive(bodies))
    seal = dict(
        files={n: writer.file_hash(PUBLIC / n) for n in NAMES},
        bindings=plan["bindings"],
        resources=resources,
        requests=len(rows),
        stops=Counter(r["stop"] for r in rows),
        tokens={
            k: sum(r["token_counts"][k] or 0 for r in rows)
            for k in rows[0]["token_counts"]
        },
        durations_ns={
            k: sum(r["durations"][k] or 0 for r in rows) for k in rows[0]["durations"]
        },
    )
    writer.immutable(PUBLIC / "freeze.json", writer.compact(seal))


def verify(native_sha):
    cases, images = sources(native_sha)
    seal = load(PUBLIC / "freeze.json")
    require(
        set(seal["files"]) == set(NAMES) and seal["requests"] == 128,
        "Incomplete joint release",
    )
    validate_files(PUBLIC, seal["files"])
    plan = load(PUBLIC / "plan.json")
    require(
        seal["bindings"] == plan["bindings"]
        and seal["bindings"].get(str((NATIVE / "freeze.json").relative_to(ROOT)))
        == native_sha,
        "Native binding mismatch",
    )
    for filename, pin in seal["bindings"].items():
        bound(ROOT / filename, pin)
    require(
        plan == make_plan(cases, images, plan["bindings"], plan["model"]),
        "Changed frozen request plan",
    )
    core = writer.runtime()
    require(
        plan["model"]["manifest_sha256"] == writer.MANIFEST_SHA
        and plan["model"]["renderer_sha256"]
        == writer.file_hash(Path(core.previous.__file__)),
        "Changed model or renderer",
    )
    raw_names = set()
    stops = Counter()
    with ZipFile(PUBLIC / "raw.zip") as raw:
        for split in SPLITS:
            prefix = "" if split == "dev" else "test_"
            rows = load(PUBLIC / (prefix + "emissions.json"))["cases"]
            members = set()
            with ZipFile(PUBLIC / (prefix + "pixels.zip")) as pixels:
                for i, (row, case) in enumerate(zip(rows, cases[split], strict=True)):
                    require(
                        (row["id"], row["component"], row["source_png"])
                        == (case["id"], case["component"], case["source"]),
                        "Released source mismatch",
                    )
                    source = row["source_png"] + ".png"
                    require(
                        pixels.read(source) == images[case["source"]]
                        and set(row["arms"]) == set(writer.ARMS),
                        "Source or arm mismatch",
                    )
                    members.add(source)
                    for arm, a in row["arms"].items():
                        name = f"{split}/{i:02d}/{arm}"
                        require(
                            (a["request_member"], a["http_member"], a["utf8_member"])
                            == (name + ".request.json", name + ".http", name + ".utf8"),
                            "Wrong raw address",
                        )
                        body = raw.read(a["request_member"])
                        http = raw.read(a["http_member"])
                        require(
                            body
                            == writer.payload(images[case["source"]], case["cues"][arm])
                            and a["request_sha256"] == writer.digest(body),
                            "Different actual request",
                        )
                        require(
                            a["donor_id"]
                            == (case["donor_id"] if arm == "exchanged" else None),
                            "Wrong donor",
                        )
                        wire = {k: a[k] for k in ("status", "http", "seconds", "error")}
                        wire["body64"] = base64.b64encode(http).decode()
                        info, _, text, image = writer.output(wire, core)
                        require(
                            all(a[k] == v for k, v in info.items())
                            and raw.read(a["utf8_member"]) == text
                            and pixels.read(a["png"] + ".png") == image,
                            "Response replay differs",
                        )
                        if a["status"] == "ok":
                            decoded = json.loads(http)
                            require(
                                a["http"] == 200
                                and decoded.get("done") is True
                                and isinstance(decoded["message"]["content"], str),
                                "Invalid successful body",
                            )
                        stops[a["stop"]] += 1
                        members.add(a["png"] + ".png")
                        raw_names.update(
                            [a["request_member"], a["http_member"], a["utf8_member"]]
                        )
                require(
                    len(members) == len(pixels.namelist())
                    and members == set(pixels.namelist()),
                    "Wrong PNG members",
                )
        require(
            len(raw_names) == len(raw.namelist()) and raw_names == set(raw.namelist()),
            "Wrong raw members",
        )
    require(stops == seal["stops"], "Stop counts disagree")
    return writer.file_hash(PUBLIC / "freeze.json")


def run(native_sha):
    if (PUBLIC / "freeze.json").exists():
        return verify(native_sha)
    group = cgroup()
    started = monotonic()
    cases, images = sources(native_sha)
    core = writer.runtime()
    assets = writer.software(core)
    pins = {
        str(p.relative_to(ROOT)): writer.file_hash(p)
        for p in (
            NATIVE / "freeze.json",
            PREP,
            ASSESSMENT,
            GATE,
            writer.PROTOCOL,
            Path(__file__),
            Path(writer.__file__),
            ROOT / "scripts/compare_qwen_fresh_translation.py",
            Path(core.previous.__file__),
            ROOT / "scripts/tla_lexical_cues.py",
            writer.MODEL / "fit.json",
        )
    }
    plan = make_plan(cases, images, pins, assets)
    writer.immutable(PUBLIC / "plan.json", writer.compact(plan))
    calls = list(jobs(cases, images))
    todo = [job for job in calls if not (WORK / job[3] / "attempt.json").exists()]
    if todo:
        with writer.private_server(core, WORK / "service") as (url, version):
            for split, row, arm, name, body in todo:
                out = writer.collect(WORK / name, url, body)
                print(name, out["status"], flush=True)
            try:
                resident = (
                    requests.get(url + "/api/ps", timeout=10).json().get("models", [])
                )
            except (requests.RequestException, ValueError):
                resident = None
            writer.immutable(
                WORK / f"runtime-{os.getpid()}.json",
                writer.compact(
                    dict(
                        server_version=version,
                        gpu=subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--id=0",
                                "--query-gpu=name,uuid,memory.total,memory.used",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                        ).strip(),
                        resident=resident,
                        requests=len(todo),
                        elapsed_seconds=monotonic() - started,
                        cpu_affinity=sorted(os.sched_getaffinity(0)),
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
                ),
            )
    publish(
        cases,
        images,
        core,
        plan,
        [load(p) for p in sorted(WORK.glob("runtime-*.json"))],
    )
    return verify(native_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--cue-freeze-sha256", required=True)
    args = parser.parse_args()
    if args.action == "verify":
        print(verify(args.cue_freeze_sha256))
    else:
        WORK.mkdir(exist_ok=True, parents=True)
        with (WORK / "owner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(run(args.cue_freeze_sha256))


if __name__ == "__main__":
    main()
