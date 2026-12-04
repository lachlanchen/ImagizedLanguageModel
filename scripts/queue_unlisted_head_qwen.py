"""Admit the serial unlisted-word comparator once its two CPU/GPU predecessors have exited."""

import argparse
import json
import os
import re
import subprocess
import sys
import time

from scripts import queue_derivative_qwen as prior
from scripts.etym import affix_definition_data as data

ROOT = data.ROOT
WORK = ROOT / "artifacts/unlisted_head_qwen"
PUBLIC = ROOT / "references/evidence/unlisted_head_qwen"
NATIVE = PUBLIC.with_name("unlisted_head_writing")
UPSTREAM = WORK.with_name("unlisted_head_writing")
SERVING = PUBLIC.with_name("derivative_gpu_serving")
SERVING_WORK = WORK.with_name("derivative_gpu_serving")
NATIVE_UNIT = "ilm-unlisted-head-writing.service"
UNIT = "ilm-unlisted-head-qwen-v1.service"
TIMER = "ilm-unlisted-head-qwen-admission.timer"
PLAN = "a5e1079377156b053b7466b6478c2ad71c48f1b4fd3eaf101a766e03a9446d50"
AVAIL = "326b009f760d3e7fb8655831757efd63d881a61c20358bd58b496049767b5a8d"
load = prior.load
write = prior.write


def gate(exit_record, launch):
    invocation = launch.get("invocation", "")
    data.check(
        re.fullmatch("[0-9a-f]{32}", invocation)
        and exit_record.get("INVOCATION_ID") == invocation,
        "Native invocation mismatch",
    )
    data.check(
        launch.get("unit", "").removesuffix(".service")
        == NATIVE_UNIT.removesuffix(".service")
        and exit_record.get("unit") == NATIVE_UNIT,
        "Unknown native unit",
    )
    data.check(
        prior.successful(exit_record) and exit_record.get("qwen_go") is True,
        "Native service has not granted clearance",
    )
    data.check(
        exit_record.get("availability_sha256") == AVAIL,
        "Wrong reference availability receipt",
    )
    native = exit_record.get("native_sha256", "")
    serving = exit_record.get("serving_sha256", "")
    data.check(
        all(
            isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin)
            for pin in (native, serving)
        ),
        "Missing native or serving release SHA",
    )
    return native, serving


def state(unit):
    return prior.command(
        "systemctl", "--user", "show", unit, "-p", "ActiveState", "--value"
    )


def sources():
    exit_path = UPSTREAM / "exit.json"
    native, serving = gate(load(exit_path), load(UPSTREAM / "launch.json"))
    data.check(
        data.sha(NATIVE / "freeze.json") == native
        and data.sha(SERVING / "result.json") == serving,
        "Changed native/serving release",
    )
    data.check(
        data.sha(PUBLIC / "requests.json") == PLAN
        and data.sha(PUBLIC.with_name("unlisted_head_cohort") / "availability.json")
        == AVAIL,
        "Changed request/qualification seal",
    )
    return dict(
        native_sha256=native,
        serving_sha256=serving,
        native_exit_sha256=data.sha(exit_path),
        availability_sha256=AVAIL,
        plan_sha256=PLAN,
    )


def producer_command(mode, src):
    return [
        sys.executable,
        "-u",
        "-m",
        "scripts.compare_unlisted_head_qwen",
        mode,
        "--native-sha",
        src["native_sha256"],
        "--serving-sha",
        src["serving_sha256"],
    ]


def work():
    src = sources()
    data.check(
        state(NATIVE_UNIT) == "inactive"
        and state("ilm-derivative-gpu-serving-v1.service") == "inactive",
        "A predecessor has not exited",
    )
    reason, resources = prior.availability()
    if reason:
        write(
            WORK / "waiting.json",
            dict(reason=reason, time=time.time(), resources=resources),
        )
        return
    from scripts import compare_unlisted_head_qwen as producer

    producer.material(src["native_sha256"], src["serving_sha256"])
    resources["tmux"] = subprocess.run(
        ["tmux", "ls", "-F", "#S"], text=True, capture_output=True
    ).stdout.splitlines()
    resources["display_ports"] = [
        line
        for line in prior.command("ss", "-lntH").splitlines()
        if re.search(r":(?:59|60)\d{2}\s", line)
    ]
    with (WORK / "launch.json").open("x") as f:
        json.dump(
            dict(
                src,
                unit=UNIT,
                invocation=os.environ["INVOCATION_ID"],
                resources=resources,
                time=time.time(),
            ),
            f,
        )
    subprocess.run(producer_command("run", src), check=True)
    subprocess.run(producer_command("finalize", src), check=True)


def ended():
    env = {
        k: os.environ.get(k)
        for k in ("INVOCATION_ID", "SERVICE_RESULT", "EXIT_CODE", "EXIT_STATUS")
    }
    launch = WORK / "launch.json"
    if not launch.exists():
        if not prior.successful(env):
            write(WORK / "preflight_failure.json", env)
        return
    start = load(launch)
    data.check(
        env["INVOCATION_ID"] == start["invocation"], "Unexpected Qwen exit invocation"
    )
    src = {k: v for k, v in start.items() if k.endswith("_sha256")}

    def digest_if_available(name):
        p = PUBLIC / name
        return data.sha(p) if p.is_file() else None

    out = dict(
        src,
        **env,
        unit=UNIT,
        time=time.time(),
        qwen_sha256=digest_if_available("freeze.json"),
        cost_sha256=digest_if_available("cost.json"),
    )
    write(WORK / "exit.json", out)


def publish(exit_record):
    src = sources()
    data.check(
        all(exit_record[k] == v for k, v in src.items()),
        "Exit receipt differs from release inputs",
    )
    if not (WORK / "started.json").is_file():
        return False
    # Also seal partial work after a terminal interruption. This mode performs no HTTP.
    if not (PUBLIC / "freeze.json").exists():
        subprocess.run(producer_command("finalize", src), check=True)
    seal = load(PUBLIC / "freeze.json")
    for name, pin in seal["files"].items():
        data.check(data.sha(PUBLIC / name) == pin, "Changed Qwen release file")
    for field, name in (("qwen_sha256", "freeze.json"), ("cost_sha256", "cost.json")):
        actual = data.sha(PUBLIC / name)
        data.check(exit_record[field] in (None, actual), "Terminal hash mismatch")
        exit_record[field] = actual
    write(PUBLIC / "unit.json", exit_record)
    paths = [
        str((PUBLIC / n).relative_to(ROOT))
        for n in (
            "responses.json",
            "raw.zip",
            "pixels.zip",
            "cost.json",
            "freeze.json",
            "unit.json",
        )
    ]
    prior.command("git", "add", "--", *paths)
    changed = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", *paths]
    ).returncode
    data.check(changed in (0, 1), "Cannot check staged release")
    if changed:
        prior.command(
            "git",
            "commit",
            "--only",
            "-m",
            "data(qwen): publish paired unlisted head definition responses",
            "--",
            *paths,
        )
    prior.command("git", "push", "origin", "HEAD:main")
    commit = prior.command("git", "log", "-1", "--format=%H", "--", paths[-1])
    write(
        WORK / "published.json",
        dict(
            commit=commit,
            qwen_sha256=exit_record["qwen_sha256"],
            cost_sha256=exit_record["cost_sha256"],
            unit_sha256=data.sha(PUBLIC / "unit.json"),
        ),
    )
    return True


def stop():
    subprocess.run(["systemctl", "--user", "stop", "--no-block", TIMER], check=True)


def admit():
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / "published.json").exists() or (WORK / "preflight_failure.json").exists():
        stop()
        return
    if (WORK / "exit.json").exists():
        if state(UNIT) in ("active", "activating", "deactivating"):
            return
        publish(load(WORK / "exit.json"))
        stop()
        return
    if (
        (WORK / "launch.json").exists()
        or not (UPSTREAM / "exit.json").is_file()
        or not (SERVING_WORK / "exit.json").is_file()
    ):
        return
    src = sources()
    if (
        state(NATIVE_UNIT) != "inactive"
        or state("ilm-derivative-gpu-serving-v1.service") != "inactive"
    ):
        return
    reason, resources = prior.availability()
    if reason:
        write(
            WORK / "waiting.json",
            dict(reason=reason, time=time.time(), resources=resources),
        )
        return
    if state(UNIT) in ("active", "activating", "deactivating"):
        return
    write(WORK / "ready.json", dict(src, resources=resources, time=time.time()))
    cmd = [
        "systemd-run",
        "--user",
        "--unit=" + UNIT,
        "--working-directory=" + str(ROOT),
    ]
    properties = [
        "CPUQuota=200%",
        "AllowedCPUs=4,5",
        "MemoryMax=14G",
        "MemorySwapMax=0",
        "RuntimeMaxSec=1200",
        "ExecStopPost=" + sys.executable + " -m scripts.queue_unlisted_head_qwen exit",
    ]
    cmd.extend("--property=" + v for v in properties)
    cmd.extend(
        "--setenv=" + v
        for v in (
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=2",
            "MKL_NUM_THREADS=1",
            "CUDA_VISIBLE_DEVICES=0",
        )
    )
    cmd.extend(
        [
            "/usr/bin/taskset",
            "-c",
            "4,5",
            sys.executable,
            "-u",
            "-m",
            "scripts.queue_unlisted_head_qwen",
            "work",
        ]
    )
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("admit", "work", "exit"))
    a = p.parse_args()
    {"admit": admit, "work": work, "exit": ended}[a.mode]()
