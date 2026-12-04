"""Admit the unlisted-word CPU writer after the preceding same-board comparison exits."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts import queue_derivative_gpu_serving as serving
from scripts import queue_derivative_qwen as queue
from scripts.etym import affix_definition_data as data

WORK = data.ROOT / "artifacts/unlisted_head_writing"
PUBLIC = data.PUBLIC.with_name("unlisted_head_writing")
SOURCE = data.PUBLIC.with_name("unlisted_head_cohort")
AVAILABILITY_SHA = "326b009f760d3e7fb8655831757efd63d881a61c20358bd58b496049767b5a8d"
UNIT = "ilm-unlisted-head-writing.service"
TIMER = "ilm-unlisted-head-writing-admission.timer"


def prerequisites():
    signoff = queue.load(serving.WORK / "exit.json")
    launch = queue.load(serving.WORK / "launched.json")
    digest = data.sha(serving.PUBLIC / "result.json")
    data.check(queue.successful(signoff) and signoff["unit"] == launch["unit"] == serving.UNIT
               and signoff["INVOCATION_ID"] == launch["invocation"] and signoff["result_sha256"] == digest,
               "Preceding GPU comparison has no matching successful exit")
    pins = serving.pins()
    eligibility = data.read(SOURCE / "availability.json", AVAILABILITY_SHA)
    data.check(eligibility["qualified"] and all(eligibility["counts"][s]["verified"] >= 16 for s in data.SPLITS),
               "Unlisted word definitions did not qualify")
    return dict(native_sha=pins["native_sha"], qwen_sha=pins["qwen_sha"], serving_sha=digest,
                availability_sha256=AVAILABILITY_SHA)


def resources():
    busy = queue.active_work()
    mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if "kB" in l}
    evidence = dict(project_jobs=busy, available_kib=mem["MemAvailable"], swap_used_kib=mem["SwapTotal"]-mem["SwapFree"],
                    swap_total_kib=mem["SwapTotal"])
    return not busy and mem["MemAvailable"] >= 24 * 2**20, evidence


def work():
    pins = prerequisites()
    admitted, observed = resources()
    if not admitted:
        queue.write(WORK / "waiting.json", observed)
        return
    observed["tmux"] = subprocess.run(["tmux", "ls", "-F", "#S"], text=True, capture_output=True).stdout.splitlines()
    observed["display_ports"] = [s for s in queue.command("ss", "-lntH").splitlines()
                                 if any(port in s for port in (":59", ":60"))]
    queue.write(WORK / "resources.json", observed)
    data.check(len(os.sched_getaffinity(0)) == 1, "Expected a pinned CPU")
    with (WORK / "launch.json").open("x") as stream:
        json.dump(dict(pins, unit=UNIT, invocation=os.environ["INVOCATION_ID"]), stream)
    from scripts.freeze_unlisted_head_writing import freeze
    print(freeze(pins["native_sha"], pins["qwen_sha"], pins["serving_sha"]), flush=True)


def record_exit():
    if not (WORK / "launch.json").exists():
        return
    launch = queue.load(WORK / "launch.json")
    exit_data = {k: os.environ.get(k) for k in ("INVOCATION_ID", "SERVICE_RESULT", "EXIT_CODE", "EXIT_STATUS")}
    data.check(exit_data["INVOCATION_ID"] == launch["invocation"], "Unmatched native invocation")
    path = PUBLIC / "freeze.json"
    pin = data.sha(path) if path.is_file() else None
    success = queue.successful(exit_data) and pin is not None
    queue.write(WORK / "exit.json", dict(exit_data, unit=UNIT, qwen_go=success, native_sha256=pin,
                serving_sha256=launch["serving_sha"], availability_sha256=launch["availability_sha256"],
                time=datetime.now(timezone.utc).isoformat()))


def publish(exit_data):
    pin = exit_data["native_sha256"]
    seal = data.validate_release(PUBLIC, pin, {"emissions.jsonl.gz", "pixels.zip"},
                                 {SOURCE / "availability.json": AVAILABILITY_SHA})
    paths = [str((PUBLIC / n).relative_to(data.ROOT)) for n in ("freeze.json", *seal["files"])]
    queue.command("git", "add", "--", *paths)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths]).returncode
    data.check(diff in (0, 1), "Cannot inspect release files")
    if diff:
        queue.command("git", "commit", "--only", "-m", "data(writer): release pictured unlisted-word definitions", "--", *paths)
    commit = queue.command("git", "log", "-1", "--format=%H", "--", paths[0])
    queue.command("git", "push", "origin", "HEAD:main")
    queue.write(WORK / "published.json", dict(commit=commit, native_sha256=pin))


def admit():
    if (WORK / "exit.json").is_file():
        outcome = queue.load(WORK / "exit.json")
        if outcome.get("qwen_go") and not (WORK / "published.json").exists():
            publish(outcome)
        queue.command("systemctl", "--user", "stop", "--no-block", TIMER)
        return
    if (WORK / "launch.json").exists() or not (serving.WORK / "exit.json").is_file():
        return
    prerequisites()
    admitted, observed = resources()
    if not admitted:
        queue.write(WORK / "waiting.json", observed)
        return
    if queue.command("systemctl", "--user", "show", UNIT, "-p", "ActiveState", "--value") != "inactive":
        return
    module = "scripts.queue_unlisted_head_writing"
    subprocess.run(["systemd-run", "--user", "--unit=" + UNIT, "--working-directory=" + str(data.ROOT),
                    "--property=CPUQuota=100%", "--property=MemoryMax=2G", "--property=MemorySwapMax=0",
                    "--property=RuntimeMaxSec=300", "--property=ExecStopPost=" + sys.executable + " -m " + module + " exit",
                    "--setenv=CUDA_VISIBLE_DEVICES=", "--setenv=OMP_NUM_THREADS=1", "--setenv=OPENBLAS_NUM_THREADS=1",
                    "--setenv=MKL_NUM_THREADS=1", "/usr/bin/taskset", "-c", "4", sys.executable, "-u", "-m", module,
                    "work"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("admit", "work", "exit"))
    action = parser.parse_args().command
    {"admit": admit, "work": work, "exit": record_exit}[action]()
