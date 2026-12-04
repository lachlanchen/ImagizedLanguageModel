"""Run the registered native GPU replay once the two source-only releases are terminal."""

import argparse
import json
import os
import re
import subprocess
import sys
import time

from scripts.etym import affix_definition_data as data
from scripts import queue_derivative_qwen as previous

PUBLIC = data.NATIVE.with_name("derivative_gpu_serving")
WORK = data.ROOT / "artifacts/derivative_gpu_serving"
TIMER = "ilm-derivative-gpu-serving-admission.timer"
UNIT = "ilm-derivative-gpu-serving-v1.service"


def stop_timer():
    subprocess.run(["systemctl", "--user", "stop", "--no-block", TIMER], check=False)


def pins():
    exit_record = previous.load(previous.WORK / "exit.json")
    unit = previous.load(data.QWEN / "unit.json")
    data.check(
        all(unit.get(k) == v for k, v in exit_record.items()),
        "Public and systemd Qwen exits differ",
    )
    qpin = exit_record["qwen_sha256"]
    npin = unit["native_sha256"]
    launch = previous.load(previous.WORK / "launched.json")
    data.check(
        previous.successful(unit)
        and unit["unit"] == previous.UNIT
        and unit["INVOCATION_ID"] == launch["invocation"],
        "Wrong Qwen invocation or exit",
    )
    data.check(
        data.sha(data.NATIVE / "freeze.json") == npin == previous.native()
        and data.sha(data.QWEN / "freeze.json") == qpin == unit["qwen_sha256"],
        "Wrong releases",
    )
    return dict(
        native_sha=npin, qwen_sha=qpin, qwen_exit_sha=data.sha(data.QWEN / "unit.json")
    )


def publish():
    result_path = PUBLIC / "result.json"
    result = previous.load(result_path)
    for name, value in result["files"].items():
        data.check(data.sha(PUBLIC / name) == value, "Changed GPU measurement archive")
    files = [
        str(p.relative_to(data.ROOT))
        for p in (result_path, *(PUBLIC / name for name in result["files"]))
    ]
    previous.command("git", "add", "--", *files)
    changed = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", *files]
    ).returncode
    data.check(changed in (0, 1), "Cannot read Git index")
    if changed:
        previous.command(
            "git",
            "commit",
            "--only",
            "-m",
            "data(derivation): release same-board GPU serving measurements",
            "--",
            *files,
        )
    commit = previous.command("git", "log", "-1", "--format=%H", "--", files[0])
    previous.command("git", "push", "origin", "HEAD:main")
    previous.write(
        WORK / "published.json",
        dict(result_sha256=data.sha(result_path), commit=commit),
    )


def admit():
    if (WORK / "published.json").exists():
        stop_timer()
        return
    if (WORK / "exit.json").exists():
        if (PUBLIC / "result.json").is_file():
            publish()
        stop_timer()
        return
    if (WORK / "launched.json").exists() or not (data.QWEN / "unit.json").is_file():
        return
    source = pins()
    if (
        previous.command(
            "systemctl", "--user", "show", previous.UNIT, "-p", "ActiveState", "--value"
        )
        != "inactive"
    ):
        return
    reason, resources = previous.availability()
    if reason:
        previous.write(WORK / "waiting.json", dict(reason=reason, resources=resources))
        return
    resources["tmux"] = subprocess.run(
        ["tmux", "ls", "-F", "#S"], capture_output=True, text=True
    ).stdout.splitlines()
    resources["display_ports"] = [
        r
        for r in previous.command("ss", "-lntH").splitlines()
        if re.search(r":(?:59|60)[0-9]{2}\s", r)
    ]
    previous.write(
        WORK / "ready.json", source | dict(resources=resources, time=time.time())
    )
    cmd = [
        "systemd-run",
        "--user",
        "--unit=" + UNIT,
        "--working-directory=" + str(data.ROOT),
    ]
    props = [
        "CPUQuota=200%",
        "MemoryMax=4G",
        "MemorySwapMax=0",
        "RuntimeMaxSec=300",
        "ExecStopPost="
        + sys.executable
        + " -m scripts.queue_derivative_gpu_serving exit",
    ]
    cmd.extend("--property=" + p for p in props)
    cmd.extend(
        "--setenv=" + x
        for x in (
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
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
            "scripts.queue_derivative_gpu_serving",
            "work",
        ]
    )
    if (
        previous.command(
            "systemctl", "--user", "show", UNIT, "-p", "ActiveState", "--value"
        )
        == "inactive"
    ):
        subprocess.run(cmd, check=True)


def work():
    source = pins()
    ready = previous.load(WORK / "ready.json")
    data.check(
        all(ready[k] == v for k, v in source.items()), "Changed serving eligibility"
    )
    reason, _ = previous.availability()
    if reason:
        return
    with (WORK / "launched.json").open("x") as f:
        json.dump(
            dict(
                source,
                unit=UNIT,
                invocation=os.environ["INVOCATION_ID"],
                time=time.time(),
            ),
            f,
        )
    from scripts.measure_derivative_gpu_serving import run

    run(source["native_sha"], source["qwen_sha"])


def exit_receipt():
    path = WORK / "launched.json"
    if not path.exists():
        return
    launch = previous.load(path)
    record = {
        k: os.environ.get(k)
        for k in ("INVOCATION_ID", "SERVICE_RESULT", "EXIT_CODE", "EXIT_STATUS")
    }
    data.check(
        record["INVOCATION_ID"] == launch["invocation"], "Wrong native GPU invocation"
    )
    result = PUBLIC / "result.json"
    previous.write(
        WORK / "exit.json",
        dict(
            record,
            time=time.time(),
            unit=UNIT,
            result_sha256=data.sha(result) if result.exists() else None,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("admit", "work", "exit"))
    {"admit": admit, "work": work, "exit": exit_receipt}[parser.parse_args().mode]()
