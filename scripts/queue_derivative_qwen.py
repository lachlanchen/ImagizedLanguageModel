"""Admit one registered GPU comparator after the matching native producer exits."""

import argparse
from datetime import datetime, timezone
import fcntl
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

from scripts.etym import affix_definition_data as data

UPSTREAM = data.ROOT / "artifacts/derivative_mask_queue"
WORK = data.ROOT / "artifacts/visual_derivative_qwen"
UNIT = "ilm-visual-derivative-qwen.service"
TIMER = "ilm-visual-derivative-qwen-admission.timer"
REQUEST_PIN = "ef4362b4c6e9c9cac3c4594199bc06d5dc32bba4df986f160dd3c26f5c3ace57"
PANEL_PIN = "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"


def load(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def successful(r):
    return (
        r.get("SERVICE_RESULT") == "success"
        and r.get("EXIT_CODE") == "exited"
        and str(r.get("EXIT_STATUS")).upper() in {"0", "SUCCESS"}
    )


def gate(exit_record, launch_record):
    invocation = launch_record.get("invocation") or ""
    data.check(
        re.fullmatch("[0-9a-f]{32}", invocation)
        and invocation == exit_record.get("INVOCATION_ID"),
        "Unmatched native invocation",
    )
    data.check(
        exit_record.get("unit") == "ilm-derivative-native-freeze.service"
        and launch_record.get("unit") == "ilm-derivative-native-freeze",
        "Wrong producer",
    )
    data.check(
        successful(exit_record) and exit_record.get("qwen_go") is True,
        "No successful native authorization",
    )
    pin = exit_record.get("native_sha256") or ""
    data.check(re.fullmatch("[0-9a-f]{64}", pin), "Missing native SHA")
    return pin


def native():
    pin = gate(
        load(UPSTREAM / "native_exit.json"), load(UPSTREAM / "native_launched.json")
    )
    data.check(
        data.sha(data.NATIVE / "freeze.json") == pin, "Live native freeze differs"
    )
    return pin


def closure(pin):
    needed = {
        s + k for s in data.SPLITS for k in (".emissions.jsonl.gz", ".pixels.zip")
    }
    bound = {
        data.RECEIPT: data.PREPARATION_SHA256,
        data.RESERVATION: PANEL_PIN,
        data.QWEN / "requests.json": REQUEST_PIN,
    }
    for folder in ("derivative_mask_writer", "derivational_definition_baseline"):
        fit = data.ROOT / "models" / folder / "fit.json"
        bound[fit] = data.sha(fit)
        for name, h in load(fit)["files"].items():
            bound[fit.parent / name] = h
    seal = data.validate_release(data.NATIVE, pin, needed, bound)
    counts = {}
    for split, n in (("dev", 699), ("test", 811)):
        name = split + ".emissions.jsonl.gz"
        touched = set()
        rows = 0
        with ZipFile(data.NATIVE / (split + ".pixels.zip")) as z, gzip.open(
            data.RESERVATION.parent / (split + ".sources.jsonl.gz"), "rt"
        ) as expected:
            for src, addr, r in zip(
                data.inputs(split),
                map(json.loads, expected),
                data.records(data.NATIVE / name, seal["files"][name]),
                strict=True,
            ):
                data.check(
                    all(src[k] == addr[k] == r[k] for k in ("id", "group", "source"))
                    and r["donor_id"] == addr["donor_id"],
                    "Detached native case",
                )
                data.check(
                    set(r["arms"])
                    == {"masked", "edit", "nearest", "base", "exchanged"},
                    "Incomplete native arms",
                )
                touched.add(r["source"])
                touched.update(a["png"] for a in r["arms"].values())
                rows += 1
            data.check(
                len(z.infolist()) == len(touched)
                and set(z.namelist()) == {h + ".png" for h in touched},
                "Archive membership differs",
            )
            for h in touched:
                data.check(
                    data.digest(z.read(h + ".png")) == h, "Mismatched native image"
                )
        data.check(
            rows == n == seal["counts"][split]["rows"], "Incomplete native release"
        )
        counts[split] = dict(rows=rows, pngs=len(touched))
    return counts


def command(*args):
    return subprocess.run(
        args, check=True, capture_output=True, text=True
    ).stdout.strip()


def active_work():
    """Identify concurrent project computations by working directory and executable."""
    busy = []
    for p in Path("/proc").glob("[0-9]*"):
        if p.name == str(os.getpid()):
            continue
        try:
            cmd = [
                os.fsdecode(x) for x in (p / "cmdline").read_bytes().split(b"\0") if x
            ]
            if not cmd:
                continue
            cwd = (p / "cwd").resolve(strict=True)
            if not cwd.is_relative_to(data.ROOT) and not any(
                x.startswith(str(data.ROOT) + "/") for x in cmd
            ):
                continue
            exe = Path(cmd[0]).name
            # Inspect the Python entry point only. A shell/editor command may quote a script.
            if exe.startswith("python"):
                entry = next(
                    (
                        x
                        for x in cmd[1:]
                        if x.endswith(".py") or x.startswith("scripts.")
                    ),
                    "",
                )
                name = entry.rsplit("/", 1)[-1].removeprefix("scripts.")
                if name.startswith(
                    (
                        "train_",
                        "fit_",
                        "freeze_",
                        "compare_",
                        "e79_learner_",
                        "build_",
                        "prepare_",
                        "evaluate_",
                        "replay_",
                        "publish_native",
                    )
                ) or re.search(r"(^|_)(train|learner|training)(_|\.|$)", name):
                    busy.append((p.name, name))
            elif exe in {"ollama", "blender", "UnrealEditor", "Unity", "lake", "ninja"}:
                busy.append((p.name, exe))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return busy


def availability():
    busy = active_work()
    if busy:
        return "project computation active", {"jobs": busy}
    if (data.ROOT / "artifacts/e66b_like_text/visual_priority.json").exists():
        return "existing project GPU ownership", {}
    mem = {
        x.split(":")[0]: int(x.split()[1])
        for x in Path("/proc/meminfo").read_text().splitlines()
        if "kB" in x
    }
    gpu = command(
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    free, util = map(int, gpu.split(","))
    before = dict(
        available_kib=mem["MemAvailable"],
        swap_used_kib=mem["SwapTotal"] - mem["SwapFree"],
        gpu_free_mib=free,
        util_percent=util,
    )
    if free < 10240 or util or mem["MemAvailable"] < 24 * 2**20:
        return "workstation resources pending", before
    with (data.ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "GPU0 lock held", before
    return None, before


def state(label, **fields):
    write(
        WORK / "admission.json",
        dict(state=label, time=datetime.now(timezone.utc).isoformat(), **fields),
    )


def worker():
    pin = native()
    counts = closure(pin)
    from scripts import compare_derivative_qwen as relay

    cases, _, _ = relay.material(pin)
    data.check(len(cases) == 48, "Expected 48 sealed wire requests")
    reason, resources = availability()
    if reason:
        state(reason, **resources)
        return
    resources["tmux"] = subprocess.run(
        ["tmux", "list-sessions", "-F", "#S"], capture_output=True, text=True
    ).stdout.splitlines()
    resources["vnc_ports"] = [
        s
        for s in command("ss", "-lnt").splitlines()
        if re.search(r":(?:59|60)[0-9]{2}\s", s)
    ]
    data.check(not (WORK / "launched.json").exists(), "Owner already launched")
    write(
        WORK / "launched.json",
        dict(
            invocation=os.environ["INVOCATION_ID"],
            unit=UNIT,
            native_sha256=pin,
            native_invocation=load(UPSTREAM / "native_exit.json")["INVOCATION_ID"],
            native_exit_sha256=data.sha(UPSTREAM / "native_exit.json"),
            counts=counts,
            requests_sha256=REQUEST_PIN,
            resources=resources,
        ),
    )
    for mode in ("run", "verify"):
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.compare_derivative_qwen",
                mode,
                "--native-sha",
                pin,
            ],
            check=True,
        )


def exit_receipt():
    r = {
        k: os.environ.get(k)
        for k in ("INVOCATION_ID", "SERVICE_RESULT", "EXIT_CODE", "EXIT_STATUS")
    }
    launched = WORK / "launched.json"
    if not launched.exists():
        if not successful(r):
            write(WORK / "admission_failure.json", r)
        return
    start = load(launched)
    data.check(start["invocation"] == r["INVOCATION_ID"], "Wrong Qwen owner")
    r.update(
        unit=UNIT,
        native_sha256=start["native_sha256"],
        native_exit_sha256=start["native_exit_sha256"],
        time=datetime.now(timezone.utc).isoformat(),
    )
    if successful(r):
        r.update(
            qwen_sha256=data.sha(data.QWEN / "freeze.json"),
            cost_sha256=data.sha(data.QWEN / "cost.json"),
        )
    write(WORK / "exit.json", r)


def publish(receipt):
    """Publish the verified outputs in one scoped commit after the service exits."""
    if (WORK / "published.json").exists():
        return
    data.check(receipt["native_sha256"] == native(), "Native release changed")
    freeze = data.read(data.QWEN / "freeze.json", receipt["qwen_sha256"])
    data.check(
        receipt["cost_sha256"] == freeze["files"]["cost.json"], "Wrong terminal costs"
    )
    for name, pin in freeze["files"].items():
        data.check(data.sha(data.QWEN / name) == pin, "Changed terminal output")
    start = load(WORK / "launched.json")
    data.check(
        start["invocation"] == receipt["INVOCATION_ID"], "Unmatched terminal Qwen owner"
    )
    public_exit = data.QWEN / "unit.json"
    unit = dict(
        receipt, source_counts=start["counts"], source_requests_sha256=REQUEST_PIN
    )
    energy_path = data.QWEN / "board_energy.json"
    observation = WORK / "board_energy.json"
    if observation.is_file():
        energy = load(observation)
    else:
        energy = dict(joules=None, reason="Optional energy record unavailable")
    energy.update(
        qwen_sha256=receipt["qwen_sha256"],
        cost_sha256=receipt["cost_sha256"],
        requests_sha256=REQUEST_PIN,
        invocation=start["invocation"],
        observer_sha256=data.sha(
            data.ROOT / "scripts/observe_derivative_board_energy.py"
        ),
        reader_sha256=data.sha(data.ROOT / "scripts/measure_writer_energy.py"),
        driver_wrapper_sha256=data.sha(data.ROOT / "scripts/with_ilm_gpu"),
    )
    if energy_path.exists():
        data.check(load(energy_path) == energy, "Different board energy receipt")
    else:
        write(energy_path, energy)
    unit["board_energy_sha256"] = data.sha(energy_path)
    if public_exit.exists():
        data.check(load(public_exit) == unit, "Different existing terminal receipt")
    else:
        write(public_exit, unit)
    owned = [
        str((data.QWEN / n).relative_to(data.ROOT))
        for n in (*freeze["files"], "freeze.json", "unit.json", "board_energy.json")
    ]
    command("git", "add", "--", *owned)
    changed = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", *owned]
    ).returncode
    data.check(changed in (0, 1), "Git index unavailable")
    if changed:
        command(
            "git",
            "commit",
            "--only",
            "-m",
            "data(derivatives): release authenticated pictured Qwen responses",
            "--",
            *owned,
        )
    commit = command(
        "git", "log", "-1", "--format=%H", "--", str(public_exit.relative_to(data.ROOT))
    )
    command("git", "push", "origin", "HEAD:main")
    write(
        WORK / "published.json",
        dict(
            commit=commit,
            qwen_sha256=receipt["qwen_sha256"],
            cost_sha256=receipt["cost_sha256"],
            unit_sha256=data.sha(public_exit),
        ),
    )


def admit():
    if (WORK / "exit.json").exists():
        receipt = load(WORK / "exit.json")
        if successful(receipt):
            publish(receipt)
    if (WORK / "exit.json").exists() or (WORK / "admission_failure.json").exists():
        subprocess.run(["systemctl", "--user", "stop", "--no-block", TIMER], check=True)
        return
    if (WORK / "launched.json").exists() or not (
        UPSTREAM / "native_exit.json"
    ).exists():
        return
    native()
    reason, resources = availability()
    if reason:
        state(reason, **resources)
        return
    argv = [
        "systemd-run",
        "--user",
        "--unit=" + UNIT,
        "--working-directory=" + str(data.ROOT),
        "--property=CPUQuota=200%",
        "--property=AllowedCPUs=4,5",
        "--property=MemoryMax=14G",
        "--property=MemorySwapMax=0",
        "--property=RuntimeMaxSec=1200",
        "--property=ExecStopPost="
        + sys.executable
        + " -m scripts.queue_derivative_qwen exit",
        "--setenv=OPENBLAS_NUM_THREADS=1",
        "--setenv=OMP_NUM_THREADS=2",
        "--setenv=CUDA_VISIBLE_DEVICES=0",
        "/usr/bin/taskset",
        "-c",
        "4,5",
        sys.executable,
        "-u",
        "-m",
        "scripts.queue_derivative_qwen",
        "work",
    ]
    current = subprocess.run(
        ["systemctl", "--user", "is-active", UNIT], text=True, capture_output=True
    )
    if current.stdout.strip() not in ("active", "activating", "deactivating"):
        subprocess.run(argv, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("admit", "work", "exit"))
    args = p.parse_args()
    {"admit": admit, "work": worker, "exit": exit_receipt}[args.mode]()
