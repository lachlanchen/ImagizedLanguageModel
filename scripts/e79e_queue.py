"""Queue E79e after the E66b B owner's verified terminal audit."""

import argparse
import ctypes
import json
from decimal import Decimal
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from scripts import e66b_setting_b_owner as station
from scripts.e66b_workstation_audit import (
    PARAMS,
    PUB,
    ROOT,
    TOK,
    TRAINER,
    WORK,
    check,
    checkpoint,
    digest,
    immutable,
    read,
    split,
)
from scripts.e79_learner_over_like_text import atomic_json

QUEUE = WORK / "early_curve"
SESSION = "ilm-e79e-early"
REG = ROOT / "references/evidence/e79e/queue_binding.json"
PROTOCOL = ROOT / "references/learner_over_like_text_early_curve_protocol.md"
PROTOCOL_HASH = "07182d413310b00c8bfb3db8363770821e67db4eb834527f59c0aac845adc70c"
SETTINGS = ("B", "A")
OPS = 167_562_240
STOP = False


def arm(setting):
    return WORK / ("setting_" + setting) / "plain_early"


def flags(setting):
    args = [
        "--mode",
        "plain",
        "--data",
        str(WORK / setting),
        "--tokenizer",
        str(TOK),
        "--out",
        str(arm(setting)),
        "--threads",
        "2",
    ]
    for k, value in dict(PARAMS, eval_minutes=0.25).items():
        args.extend(["--" + k.replace("_", "-"), str(value)])
    return args


def binding():
    check(digest(PROTOCOL) == PROTOCOL_HASH, "Different E79e protocol")
    sources = [
        PROTOCOL,
        Path(__file__).resolve(),
        ROOT / "scripts/run_e79e_queue.sh",
        *station.SOURCES,
        PUB / "setting_A/verification.json",
        PUB / "setting_A.json",
        PUB / "setting_B_launch.json",
    ]
    return dict(
        protocol_commit="3ccfdbd934a4c30ca6adc16efb18b5fed5583eaf",
        request_commit="739781f05b520f4ab6a8db9285bb08c12252c295",
        sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
        order=list(SETTINGS),
        flags={
            s: [v.removeprefix(str(ROOT) + "/") for v in flags(s)] for s in SETTINGS
        },
        input_manifests={s: digest(WORK / s / "manifest.json") for s in SETTINGS},
        prerequisite="B owner's terminal audit receipt, matching setting_B.json and released E66b owner lock",
        activation="Seal each original data, memory and registered plain baseline before the corresponding arm",
        first_saved_checkpoint_at_or_after_trained_seconds=300,
        nearest_early_seconds=300,
        baseline="first noninitial registered plain evaluation in the same setting",
        eligibility="absolute difference in test network bits per character <= 0.05, separately per setting",
        operations_per_training_token=OPS,
        gpu_uuid=station.GPU,
        session=SESSION,
        priority_file=str(station.CLAIM.relative_to(ROOT)),
        status=str((QUEUE / "status.json").relative_to(ROOT)),
    )


def status(state, **fields):
    atomic_json(
        QUEUE / "status.json",
        dict(state=state, utc=station.now(), pid=os.getpid(), tmux=SESSION, **fields),
    )


def terminal_b():
    status_file = station.RUN / "status.json"
    if not status_file.exists():
        return False
    s = read(status_file)
    if (s.get("stage"), s.get("status")) != ("audit", "complete"):
        return False
    check(
        s["result_sha256"] == digest(WORK / "setting_B.json"),
        "B audit/result digest mismatch",
    )
    return True


def activate(setting):
    man, _, _ = split(setting)
    registered = WORK / f"setting_{setting}.json"
    if setting == "A":
        check(
            digest(registered) == digest(PUB / "setting_A.json"),
            "A registered result changed",
        )
        seal = read(PUB / "setting_A/verification.json")
        check(
            digest(WORK / "A/memory.npz") == seal["memory_npz_sha256"],
            "A memory changed",
        )
    else:
        station.verify_memory()
    result = read(registered)
    rows = result["curves"]["plain"]
    check(
        result["manifest"] == man
        and result["memory"] == read(WORK / setting / "memory.json")
        and not result["smoke_test"]
        and len(rows) == 25
        and rows[0]["step"] == 0
        and rows[-1]["seconds"] >= 7200
        and 299.9 <= rows[1]["seconds"] <= 305,
        "Incomplete plain baseline",
    )
    first = rows[1]
    out = arm(setting)
    activation = dict(
        setting=setting,
        queue_binding_sha256=digest(REG),
        manifest_sha256=digest(WORK / setting / "manifest.json"),
        tokenizer_sha256=man["tokenizer_sha256"],
        tokens_sha256=man["sha256"],
        result_sha256=digest(registered),
        memory_npz_sha256=read(PUB / "setting_A/verification.json")["memory_npz_sha256"]
        if setting == "A"
        else read(station.RUN / "memory/completion.json")["npz_sha256"],
        memory_json_sha256=digest(WORK / setting / "memory.json"),
        plain_baseline=first,
        flags=flags(setting),
    )
    path = out / "activation.json"
    check(
        path.exists() or not out.exists() or not any(out.iterdir()),
        "Unbound existing early output",
    )
    immutable(path, station.serialized(activation))
    return activation


def evaluate_gate(rows, baseline):
    near = min(rows, key=lambda row: abs(row["trained_seconds"] - 300))
    early = near["bits_per_character"]["test"]["network"]
    ref = baseline["test"]["network"]
    gap = abs(Decimal(str(early)) - Decimal(str(ref)))
    return dict(
        early_step=near["step"],
        early_seconds=near["trained_seconds"],
        early_test_bpc=early,
        registered_step=baseline["step"],
        registered_seconds=baseline["seconds"],
        registered_test_bpc=ref,
        absolute_difference_bpc=float(gap),
        limit_bpc=0.05,
        eligible=gap <= Decimal(".05"),
    )


def seal(setting, activation):
    out = arm(setting)
    rows = [json.loads(line) for line in (out / "log.jsonl").read_bytes().splitlines()]
    last, trained, _ = checkpoint(out / "checkpoint.pt")
    check(
        trained >= 300
        and last == rows[-1]["step"]
        and abs(rows[-1]["trained_seconds"] - trained) <= 0.051
        and rows[0]["step"] == 0
        and rows[0]["trained_seconds"] < 1
        and all(r["trained_seconds"] <= 300 for r in rows[:-1]),
        "Wrong first fully saved endpoint",
    )
    for row in rows[:-1]:
        if row["trained_seconds"] == 300:
            exact = read(out / "subthreshold.json")
            check(
                exact["step"] == row["step"] and exact["seconds"] < 300,
                "Earlier eligible checkpoint",
            )
    files = {}
    man = read(WORK / setting / "manifest.json")
    for i, r in enumerate(rows):
        check(
            r["mode"] == "plain"
            and r["tokens_seen"] == r["step"] * PARAMS["seq"] * PARAMS["batch"],
            "Invalid training exposure",
        )
        if i:
            check(
                r["step"] > rows[i - 1]["step"]
                and r["trained_seconds"] - rows[i - 1]["trained_seconds"] >= 14.89,
                "Invalid early grid",
            )
        p = out / "evals" / f"step_{r['step']:08d}.npz"
        files[p.name] = digest(p)
        with np.load(p, allow_pickle=False) as z:
            check(set(z.files) == {"dev", "test"}, "Missing probability array")
            for part in z.files:
                a = z[part]
                check(
                    a.dtype == np.float32
                    and a.shape == (man[part + "_tokens"] - 1,)
                    and np.all((a > 0) & (a <= 1)),
                    "Invalid probabilities",
                )
                score = float(
                    -np.log2(a.astype(np.float64)).mean()
                    * man[part + "_tokens"]
                    / man[part + "_characters"]
                )
                check(
                    abs(score - r["bits_per_character"][part]["network"]) < 2e-6,
                    "Early probability recount differs",
                )
    check(
        set(files) == {p.name for p in (out / "evals").glob("*.npz")},
        "Extra evaluation",
    )
    gate = evaluate_gate(rows, activation["plain_baseline"])
    receipt = dict(
        activation_sha256=digest(out / "activation.json"),
        log_sha256=digest(out / "log.jsonl"),
        evals_sha256=files,
        checkpoint_sha256=digest(out / "checkpoint.pt"),
        endpoint_seconds=trained,
        qualification=gate,
    )
    if gate["eligible"]:
        receipt["qualified_curve"] = [
            dict(
                trained_seconds=r["trained_seconds"],
                tokens=r["tokens_seen"],
                network_operations=r["tokens_seen"] * OPS,
                test_bpc=r["bits_per_character"]["test"]["network"],
            )
            for r in rows
        ]
    immutable(out / "qualification.json", station.serialized(receipt))
    return gate


def saved_endpoint(out):
    """The log and probability file precede the native checkpoint's atomic rename."""

    ledger, ck = out / "log.jsonl", out / "checkpoint.pt"
    if not ledger.exists() or not ck.exists():
        return False
    raw = ledger.read_bytes()
    if not raw.endswith(b"\n"):
        return False
    row = json.loads(raw.splitlines()[-1])
    if row["trained_seconds"] < 300:
        return False
    step, t, _ = checkpoint(ck)
    if step == row["step"] and t < 300:
        immutable(
            out / "subthreshold.json", station.serialized({"step": step, "seconds": t})
        )
    return (
        step == row["step"]
        and t >= 300
        and (out / "evals" / f"step_{step:08d}.npz").exists()
    )


def gpu_child(setting, parent):
    # Exit if a supervisor is killed, including the race before prctl installs the signal.
    import runpy

    check(
        ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
        and os.getppid() == parent,
        "Supervisor exited",
    )
    import torch

    check(
        torch.cuda.is_available()
        and "4090 D" in torch.cuda.get_device_name()
        and torch.cuda.mem_get_info()[0] >= 20 * station.GIB,
        "CUDA preflight failed",
    )
    sys.argv = [str(TRAINER), *flags(setting)]
    runpy.run_path(str(TRAINER), run_name="__main__")


def measure(setting, fds, admission):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    out = arm(setting)
    proc = subprocess.Popen(
        [
            "taskset",
            "-c",
            "6,7",
            sys.executable,
            "-u",
            "-m",
            "scripts.e79e_queue",
            "worker",
            setting,
            str(os.getpid()),
        ],
        cwd=ROOT,
        env=env,
        pass_fds=fds,
    )
    try:
        status("measuring", setting=setting, child=proc.pid, admission=admission)
        next_check = 0
        while proc.poll() is None and not STOP:
            if saved_endpoint(out):
                return True
            if time.monotonic() >= next_check:
                _, pids = station.gpu_status()
                stats = station.resources()
                if (
                    station.claimed()
                    or any(p != proc.pid for p in pids)
                    or min(stats["host_free"], stats["disk_free"]) < 8 * station.GIB
                ):
                    break
                next_check = time.monotonic() + 3
            time.sleep(0.25)
        check(proc.poll() is None, f"Unexpected trainer exit {proc.returncode}")
        return False
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()


def queue():
    global STOP

    def stop(*_):
        global STOP
        STOP = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    QUEUE.mkdir(parents=True, exist_ok=True)
    with station.lock(QUEUE / "owner.lock") as own:
        if own is None:
            return
        check(binding() == read(REG), "Queue registration changed")
        status(
            "waiting for terminal B audit",
            binding_sha256=digest(REG),
            b_status=str(station.RUN / "status.json"),
        )
        while not STOP and not terminal_b():
            time.sleep(30)
        for setting in SETTINGS:
            if STOP:
                return
            active = activate(setting)
            while not STOP:
                # Neither lock is requested while B is active. No blocking GPU waiter is created.
                with station.lock(WORK / "owner.lock") as serial, station.lock(
                    station.GPU_LOCK
                ) as gpu:
                    free, pids = station.gpu_status()
                    stats = station.resources()
                    if (
                        serial
                        and gpu
                        and station.room("plain", stats, station.claimed(), free, pids)
                    ):
                        check(
                            binding() == read(REG) and terminal_b(),
                            "Prerequisite or binding changed",
                        )
                        out = arm(setting)
                        station.reconcile(out)
                        if not saved_endpoint(out):
                            done = measure(
                                setting,
                                tuple(f.fileno() for f in (own, serial, gpu)),
                                dict(**stats, free_gpu_mib=free, compute_pids=pids),
                            )
                        else:
                            done = True
                        if done:
                            station.reconcile(out)
                            seal(setting, active)
                            break
                status("waiting for idle GPU", setting=setting)
                time.sleep(15)
        if not STOP:
            status(
                "complete",
                qualifications={
                    s: read(arm(s) / "qualification.json")["qualification"]
                    for s in SETTINGS
                },
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["bind", "wait", "worker"])
    ap.add_argument("setting", choices=SETTINGS, nargs="?")
    ap.add_argument("parent", type=int, nargs="?")
    args = ap.parse_args()
    if args.mode == "bind":
        immutable(REG, station.serialized(binding()))
    elif args.mode == "worker":
        gpu_child(args.setting, args.parent)
    else:
        try:
            queue()
        except Exception as error:
            status("failed", reason=repr(error))
            raise
