"""Single serial E66b owner. Run from main with scripts/run_e66b_setting_b.sh."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.e66b_workstation_audit import (
    ARMS,
    PARAMS,
    PINS,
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

RUN = WORK / "setting_B"
DATA = WORK / "B"
GPU_LOCK = ROOT / "artifacts/ilm_gpu0.lock"
GPU = "GPU-077122e0-45dd-912d-2a45-28db58a3245b"
CLAIM = WORK / "visual_priority.json"
GIB = 1 << 30
# Actual 24-bit E64 Mixer.STATE inventory at vocabulary 6,400.
STATE_BYTES = 5_207_389_412
T = 339_389_076
# Includes an old unlinked, copy-on-write restore, plus both state generations.
DISK = 3 * STATE_BYTES + 2 * (4 * T) + 3 * 310_060_133 + 2 * GIB
RAM = {
    "memory": 2 * STATE_BYTES + 12 * T + 3 * GIB,
    "plain": 12 * GIB,
    "beside": 14 * GIB,
    "audit": 8 * GIB,
}
SOURCES = [
    *PINS,
    Path(__file__).resolve(),
    ROOT / "scripts/e66b_resumable_memory.py",
    ROOT / "scripts/e66b_workstation_audit.py",
    ROOT / "scripts/e79_learner_over_like_text.py",
    ROOT / "scripts/run_e66b_setting_b.sh",
    ROOT / "scripts/with_ilm_gpu",
]
STOP = False


def now():
    return datetime.now(timezone.utc).isoformat()


def serialized(data):
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


@contextmanager
def lock(path):
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield f


def waiting(path):
    st = path.stat()
    key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    return any(
        "->" in line and key in line.split()
        for line in Path("/proc/locks").read_text().splitlines()
    )


def claimed():
    if CLAIM.exists():
        try:
            claim = read(CLAIM)
            pid = claim["pid"]
            check(
                isinstance(pid, int)
                and not isinstance(pid, bool)
                and pid > 0
                and claim["reason"],
                "Invalid visual claim",
            )
            if Path(f"/proc/{pid}").exists():
                return True
        except (OSError, ValueError, TypeError, KeyError):
            return True  # also protects a claim while it is being written
    return waiting(GPU_LOCK)


def gpu_status():
    def query(option):
        return subprocess.check_output(
            ["nvidia-smi", option, "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        ).splitlines()

    cards = query("--query-gpu=index,uuid,memory.free")
    (card,) = [s for s in cards if s.split(",")[0].strip() == "0"]
    _, uid, free = map(str.strip, card.split(","))
    check(uid == GPU, "Unexpected GPU0 UUID")
    pids = [
        int(s.split(",")[1])
        for s in query("--query-compute-apps=gpu_uuid,pid")
        if s.split(",")[0].strip() == GPU
    ]
    return int(free), pids


def resources():
    info = {
        s.split(":")[0]: int(s.split()[1]) * 1024
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith(("MemAvailable:", "SwapTotal:", "SwapFree:"))
    }
    return dict(
        host_free=info["MemAvailable"],
        swap_used=info["SwapTotal"] - info["SwapFree"],
        disk_free=shutil.disk_usage(WORK).free,
    )


def room(stage, stats, visual, free_gpu, pids):
    reserve = (48 if visual else 8) * GIB
    return (
        stats["host_free"] >= RAM[stage] + reserve
        and stats["disk_free"] >= DISK + reserve
        and (stage not in ARMS or not visual and not pids and free_gpu >= 20 * 1024)
    )


def event(stage, status, **details):
    rec = dict(
        utc=now(),
        pid=os.getpid(),
        tmux="ilm-e66b-setting-b",
        stage=stage,
        status=status,
        **details,
    )
    atomic_json(RUN / "status.json", rec)
    with (RUN / "events.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")


def register():
    man, _, cut = split("B")
    data = RUN / "data"
    if not data.is_symlink():
        data.symlink_to("../B", target_is_directory=True)
    check(data.resolve() == DATA, "Unexpected data link")
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in SOURCES}
    for name, h in hashes.items():
        check(
            sha256(
                subprocess.check_output(["git", "show", "HEAD:" + name], cwd=ROOT)
            ).hexdigest()
            == h,
            "Uncommitted execution source: " + name,
        )
    binding = dict(
        setting="B",
        manifest_sha256=digest(DATA / "manifest.json"),
        raw_source_sha256=man["file_sha256"],
        shared_document=cut,
        recipe=PARAMS,
        threads={"memory": 1, "network": 2},
        gpu_uuid=GPU,
        source_sha256=hashes,
        expected_A_memory_sha256=read(PUB / "setting_A/verification.json")[
            "memory_npz_sha256"
        ],
        state_bytes=STATE_BYTES,
        disk_admission_bytes=DISK,
        ram_admission_bytes=RAM,
    )
    immutable(RUN / "binding.json", serialized(binding))
    atomic_json(
        RUN / "handoff.json",
        dict(
            session="ilm-e66b-setting-b",
            start="bash scripts/run_e66b_setting_b.sh",
            current="status.json",
            attempts="events.jsonl",
            logs="owner.log",
            binding="binding.json",
            pid=os.getpid(),
            priority_claim=str(CLAIM.relative_to(ROOT)),
            claim_fields={"pid": "live visual owner PID", "reason": "visual job"},
            memory_state="memory/roll",
            memory_trace="memory/train_bits.f32",
            arm_state="<arm>/checkpoint.pt",
            expected_output=str((WORK / "setting_B.json").relative_to(ROOT)),
            code_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
    )
    return binding


def reconcile(out):
    """A native evaluation writes probabilities, log, then atomically replaces the checkpoint."""
    ck = out / "checkpoint.pt"
    step, seconds = checkpoint(ck)[:2] if ck.exists() else (-1, 0)
    ledger = out / "log.jsonl"
    lines = ledger.read_bytes().splitlines(keepends=True) if ledger.exists() else []
    retained = []
    for line in lines:
        if step < 0 or (retained and retained[-1][0]["step"] == step):
            break
        row = json.loads(line)
        check(
            row["step"] <= step
            and (not retained or retained[-1][0]["step"] < row["step"]),
            "Checkpoint ledger is inconsistent",
        )
        check(
            (out / "evals" / f"step_{row['step']:08d}.npz").is_file(),
            "Committed evaluation missing",
        )
        retained.append((row, line))
    if step >= 0:
        check(
            retained
            and retained[-1][0]["step"] == step
            and abs(retained[-1][0]["trained_seconds"] - seconds) <= 0.051,
            "Last committed evaluation differs from checkpoint",
        )
    # The native trainer evaluates again when its loaded step is zero.
    if step == 0:
        # Removing the seed checkpoint first makes pruning its log crash-safe.
        ck.unlink()
        retained = []
    committed = {f"step_{row['step']:08d}.npz" for row, _ in retained}
    extra = [p for p in (out / "evals").glob("step_*.npz") if p.name not in committed]
    if extra or len(retained) < len(lines) or ck.with_suffix(".next.pt").exists():
        recovery = out / "recovery" / str(time.time_ns())
        recovery.mkdir(parents=True)
        for p in extra:
            p.rename(recovery / p.name)
        if ledger.exists():
            (recovery / "old_log.jsonl").write_bytes(ledger.read_bytes())
            tmp = ledger.with_suffix(".next")
            tmp.write_bytes(b"".join(line for _, line in retained))
            tmp.replace(ledger)
        ck.with_suffix(".next.pt").unlink(missing_ok=True)
    return seconds >= 7200


def verify_memory():
    meta = read(DATA / "memory.json")
    seal = read(RUN / "memory/completion.json")
    check(
        meta["frozen_read_repeats"]
        and meta["mixer_bits"] == 24
        and meta["seconds"] > 0
        and seal["binding"] == digest(RUN / "binding.json")
        and seal["identical_A_prefix_tokens"] == 50_000_000
        and seal["npz_sha256"] == digest(DATA / "memory.npz")
        and seal["train_tokens"] == T,
        "Incomplete B memory receipt",
    )


def launch(stage, owner_fd, card_fd, admission):
    cpus = "6,7" if stage in ARMS else "6"
    cmd = ["taskset", "-c", cpus, sys.executable, "-u", "-m"]
    if stage == "memory":
        cmd += ["scripts.e66b_resumable_memory"]
    elif stage == "audit":
        cmd += ["scripts.e66b_workstation_audit", "B"]
    else:
        cmd += ["scripts.e66b_setting_b_owner", "network", stage]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0" if stage in ARMS else "",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    child = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        pass_fds=tuple(fd for fd in (owner_fd, card_fd) if fd is not None),
    )
    started = time.monotonic()
    event(stage, "running", child=child.pid, cpu=cpus, admission=admission, command=cmd)
    reason = None
    peak = 0
    lowest_gpu_free = admission["free_gpu_mib"]
    try:
        while child.poll() is None:
            try:
                for s in Path(f"/proc/{child.pid}/status").read_text().splitlines():
                    if s.startswith("VmHWM:"):
                        peak = max(peak, int(s.split()[1]) * 1024)
            except FileNotFoundError:
                pass
            free_gpu, pids = gpu_status()
            lowest_gpu_free = min(lowest_gpu_free, free_gpu)
            competing_job = any(pid != child.pid for pid in pids)
            with lock(GPU_LOCK) as free:
                visual = (
                    claimed() or competing_job or (card_fd is None and free is None)
                )
            reserve = (48 if visual else 8) * GIB
            stats = resources()
            if (
                STOP
                or (visual and stage in ARMS)
                or min(stats["host_free"], stats["disk_free"]) < reserve
            ):
                reason = (
                    "stop requested" if STOP else "visual claim or resource reserve"
                )
                child.terminate()
                break
            time.sleep(5)
        code = child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()
    event(
        stage,
        "yielded" if reason else "exited",
        child=child.pid,
        returncode=code,
        reason=reason,
        process_wall_seconds=time.monotonic() - started,
        sampled_peak_rss_bytes=peak,
        lowest_device_free_mib=lowest_gpu_free,
    )
    if reason:
        return False
    check(code == 0, f"{stage} exited with code {code}; inspect owner.log")
    return True


def execute():
    global STOP

    def stop(*_):
        global STOP
        STOP = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    RUN.mkdir(parents=True, exist_ok=True)
    with lock(WORK / "owner.lock") as owner:
        if owner is None:
            print("Existing E66b owner has the lock", flush=True)
            return 75
        binding = register()
        check(
            digest(WORK / "A/memory.npz") == binding["expected_A_memory_sha256"],
            "A memory prefix reference changed",
        )
        for stage in ("memory", *ARMS, "audit"):
            if stage == "memory" and (DATA / "memory.json").exists():
                continue
            if stage in ARMS:
                verify_memory()
            while not STOP:
                with lock(GPU_LOCK) as card:
                    free_gpu, pids = gpu_status()
                    visual = claimed() or card is None or bool(pids)
                    stats = resources()
                    if room(stage, stats, visual, free_gpu, pids):
                        if stage in ARMS and reconcile(RUN / stage):
                            break
                        for name, h in binding["source_sha256"].items():
                            check(
                                digest(ROOT / name) == h,
                                "Bound source changed: " + name,
                            )
                        if stage not in ARMS and card:
                            fcntl.flock(card, fcntl.LOCK_UN)
                        if launch(
                            stage,
                            owner.fileno(),
                            card.fileno() if stage in ARMS else None,
                            dict(
                                **stats,
                                visual=visual,
                                free_gpu_mib=free_gpu,
                                compute_pids=pids,
                                required_ram=RAM[stage],
                                required_disk=DISK,
                            ),
                        ):
                            if stage in ARMS:
                                check(
                                    reconcile(RUN / stage),
                                    "Incomplete network training",
                                )
                            break
                    else:
                        event(
                            stage,
                            "waiting",
                            **stats,
                            visual=visual,
                            free_gpu_mib=free_gpu,
                            compute_pids=pids,
                        )
                if not STOP:
                    time.sleep(30)
            if STOP:
                return 75
        event("audit", "complete", result_sha256=digest(WORK / "setting_B.json"))
    return 0


def neural(arm):
    import runpy
    import torch

    check(
        arm in ARMS
        and torch.cuda.is_available()
        and torch.cuda.mem_get_info()[0] >= 20 * GIB
        and "4090 D" in torch.cuda.get_device_name(),
        "Registered CUDA device unavailable",
    )
    sys.argv = [
        str(TRAINER),
        "--mode",
        arm,
        "--data",
        str(DATA),
        "--out",
        str(RUN / arm),
        "--tokenizer",
        str(TOK),
        "--threads",
        "2",
    ]
    for k, v in PARAMS.items():
        sys.argv.extend(["--" + k.replace("_", "-"), str(v)])
    runpy.run_path(str(TRAINER), run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1:2] == ["network"]:
        neural(sys.argv[2])
    else:
        try:
            raise SystemExit(execute())
        except Exception as e:
            event("owner", "failed", error=repr(e))
            raise
