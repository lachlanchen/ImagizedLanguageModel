"""One CPU owner for the registered E79 comparison. See references/e79_workstation_owner.md."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from importlib.metadata import version
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

if __package__:
    from .e79_station_certs import Waiting, certificates, put, read, require
else:
    from e79_station_certs import Waiting, certificates, put, read, require

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/e79_station"
PUBLIC = ROOT / "references/evidence/e79_station"
A, B = (ROOT / "artifacts/e66b_like_text" / k for k in ("A", "B"))
CORE = "scripts/e79_learner_over_like_text.py"
MIXER = "ilm/mixer.py"
PROTOCOL = "references/learner_over_like_text_protocol.md"
E77 = "references/evidence/e77_pair_vectors/result.json"
E78 = "references/evidence/e78_scale_vectors/result.json"
A_SEAL = "references/evidence/e66b_like_text/split_a.json"
B_SEAL = "references/evidence/e79_station/setting_b_data.json"
ATTEST = WORK / "core_attestation.json"
ACTIVATION = WORK / "activation.json"
REG = PUBLIC / "owner_registration.json"
GIB = 1 << 30
SESSION = "ilm-e79-cpu"
BITS = (24, 25)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


STARTED_SOURCES = {
    str(p.relative_to(ROOT)): sha(p)
    for p in (
        Path(__file__).resolve(),
        Path(__file__).with_name("e79_station_certs.py").resolve(),
    )
}


def committed(path):
    rel = str(path.relative_to(ROOT))
    result = subprocess.run(
        ["git", "show", "HEAD:" + rel], cwd=ROOT, capture_output=True
    )
    require(
        result.returncode == 0 and sha256(result.stdout).hexdigest() == sha(path),
        "Waiting for committed source or receipt: " + rel,
    )


def decision(result, protocol, clauses):
    require(
        result["protocol"] == protocol
        and result["signs_read"] == 1 << 26
        and result["measured"] == dict(first=1 << 25, last=(1 << 26) - 1)
        and result["cells_log2"] == 22
        and result["vector_numbers_a_side"] == 256,
        "Wrong registered E77/E78 population",
    )
    passed = []
    for label, difference, left, right, threshold in clauses:
        d = result["differences"][difference]
        require(
            all(math.isfinite(d[k]) for k in ("lo", "mean", "hi"))
            and d["lo"] <= d["hi"]
            and math.isclose(
                d["mean"],
                result["arms"][left]["bits_per_token"]
                - result["arms"][right]["bits_per_token"],
                abs_tol=1e-8,
            ),
            f"Invalid paired interval: {difference}",
        )
        yes = d["mean"] <= threshold and d["hi"] < 0
        require(
            result["predictions"][label] is yes,
            f"Published decision disagrees with {difference}",
        )
        passed.append(yes)
    return passed


def choose_recipe(r77, r78):
    (pair,) = decision(
        r77,
        "references/pair_vectors_protocol.md",
        [("pairs_help", "pairs_minus_gain", "tok_pairs", "tok_gain", -0.04)],
    )
    scales, reset = decision(
        r78,
        "references/scale_vectors_protocol.md",
        [
            (
                "a_vector_a_scale_helps",
                "svec_minus_pairs",
                "tok_svec",
                "tok_pairs",
                -0.02,
            ),
            (
                "clearing_the_field_helps_on_top",
                "svec_reset_minus_svec",
                "tok_svec_reset",
                "tok_svec",
                -0.008,
            ),
        ],
    )
    require(
        r77["arms"]["tok_pairs"] == r78["arms"]["tok_pairs"],
        "E78 control differs from frozen E77 arm",
    )
    if scales:
        recipe = ("e78" if pair else "e76s") + ("r" if reset else "")
    else:
        recipe = "e77" if pair else "e76"
    return recipe, dict(e77_1=pair, e78_1=scales, e78_3=reset)


def gates():
    sources, (recipe, clauses) = certificates(ROOT, WORK, [E77, E78], choose_recipe)
    paths = [ROOT / B_SEAL, ATTEST, B / "manifest.json"]
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.is_file()]
    if not sources:
        missing.extend(clauses)
    require(not missing, "Waiting for " + ", ".join(missing))
    committed(REG)
    reg = read(REG)
    require(
        all(reg["source_sha256"][name] == h for name, h in STARTED_SOURCES.items()),
        "Restart the registered station owner after an implementation change",
    )
    for name, h in reg["source_sha256"].items():
        require(sha(ROOT / name) == h, "Registered station dependency changed: " + name)
    for path in [
        ROOT / B_SEAL,
        ROOT / CORE,
        ROOT / MIXER,
        ROOT / "ilm/__init__.py",
    ]:
        committed(path)
    att = read(ATTEST)
    require(
        att["attested_by"] in ("Laplace", "owner", "Lachlan")
        and att["production_ready"] is True,
        "Fixed core has not been attested for production",
    )
    for name in (CORE, MIXER):
        require(
            att["code_sha256"][name] == sha(ROOT / name),
            "Attested code changed: " + name,
        )
    evidence = (ROOT / att["evidence_path"]).resolve()
    require(
        evidence.is_relative_to(ROOT) and sha(evidence) == att["evidence_sha256"],
        "Fixed-core evidence mismatch",
    )
    a = read(A / "manifest.json")
    b = read(B / "manifest.json")
    receipt = read(ROOT / B_SEAL)
    require(
        receipt["status"] == "pass"
        and receipt["manifest"] == b
        and all(
            receipt[k] is True
            for k in (
                "registered_dev_test_reencoding_exact",
                "independently_verified_full_source_roster",
                "source_sha256_checked",
                "token_payload_sha256_checked",
            )
        )
        and receipt["A_training_prefix"]["verified_equal"] is True
        and receipt["A_training_prefix"]["audit_sha256"] == sha(ROOT / A_SEAL),
        "Incomplete B source or prefix audit",
    )
    require(
        a == read(ROOT / A_SEAL)["manifest"]
        and a["setting"] == "A"
        and a["train_tokens"] == 50_000_000
        and b["setting"] == "B"
        and b["boundary_line"] is None
        and b["train_tokens"] > 1 << 28
        and a["protocol"] == b["protocol"]
        and a["rule"] == b["rule"]
        and a["file_sha256"] == b["file_sha256"]
        and a["tokenizer_sha256"] == b["tokenizer_sha256"]
        and all(
            m["smoke_test"] is False and m["dev_tokens"] == m["test_tokens"] == 65536
            for m in (a, b)
        ),
        "Incorrect setting A/B",
    )
    return dict(
        recipe=recipe,
        clauses=clauses,
        certificate_sources=sources,
        core_sha256={p: sha(ROOT / p) for p in (CORE, MIXER, "ilm/__init__.py")},
        receipt_sha256={
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                WORK / "certificates.json",
                ROOT / B_SEAL,
                ROOT / A_SEAL,
                ATTEST,
                REG,
                A / "manifest.json",
                B / "manifest.json",
            ]
        },
        b_train_tokens=b["train_tokens"],
        python=sys.executable,
        versions={k: version(k) for k in ("numpy", "numba", "scipy", "llvmlite")},
        python_version=sys.version,
    )


def verify_arrays():
    import numpy as np

    receipt = read(ROOT / B_SEAL)
    files = receipt["files_sha256"]
    require(
        set(files)
        == {
            "train_tokens.npy",
            "dev_tokens.npy",
            "test_tokens.npy",
            "manifest.json",
            "roster.json",
            "roster.jsonl",
        },
        "Unexpected setting B receipt schema",
    )
    for name, h in files.items():
        require(sha(B / name) == h, "B file hash differs: " + name)
    for folder in (A, B):
        m = read(folder / "manifest.json")
        for part in ("train_tokens", "dev_tokens", "test_tokens"):
            x = np.load(folder / (part + ".npy"), mmap_mode="r", allow_pickle=False)
            require(
                x.dtype == np.int32
                and x.shape == (m[part],)
                and x.offset + x.nbytes == (folder / (part + ".npy")).stat().st_size,
                "Unexpected array shape",
            )
            h = sha256()
            for i in range(0, len(x), 1 << 20):
                h.update(x[i : i + (1 << 20)])
            require(
                h.hexdigest() == m["sha256"][part], "Token payload changed: " + part
            )
    return files


def visual_reserve():
    parent = ROOT / "artifacts/discofuse_paired_writer"
    return (
        8
        if all(
            path.is_file() and path.stat().st_size > 0
            for path in (
                parent / arm / "evaluation/result.json"
                for arm in ("ordinary", "paired")
            )
        )
        else 48
    ) * GIB


def available():
    return next(
        int(s.split()[1]) * 1024
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith("MemAvailable:")
    )


def room(ram, disk):
    reserve = visual_reserve()
    require(
        available() >= ram + reserve,
        f"Waiting for {ram/GIB:.2f} GiB RAM plus {reserve/GIB:g} GiB reserved",
    )
    require(
        shutil.disk_usage(WORK).free >= disk + reserve,
        f"Waiting for {disk/GIB:.2f} GiB disk plus {reserve/GIB:g} GiB reserved",
    )


def other_run():
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = p.read_bytes().split(b"\0")
            if not any(
                arg.endswith(b"/e79_learner_over_like_text.py")
                or arg == b"e79_learner_over_like_text.py"
                for arg in args
            ):
                continue
            if b"run" in args or b"admit" in args:
                return p.parent.name
        except (OSError, ValueError):
            continue
    return None


def snapshot(binding):
    folder = WORK / "sources" / binding["core_sha256"][CORE]
    for name, h in (
        binding["core_sha256"] | {PROTOCOL: read(REG)["source_sha256"][PROTOCOL]}
    ).items():
        path = folder / name
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            tmp = path.with_suffix(".copy")
            shutil.copyfile(ROOT / name, tmp)
            require(sha(tmp) == h, "Code changed during snapshot")
            tmp.replace(path)
        require(sha(path) == h, "Changed private execution snapshot")
    return folder / CORE


def env_setup():
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        NUMBA_CACHE_DIR=str(WORK / "numba-cache"),
    )
    os.nice(10)


def status(state, **kw):
    path = WORK / "status.json"
    value = dict(
        tmux=SESSION,
        pid=os.getpid(),
        cpu=sorted(os.sched_getaffinity(0)),
        state=state,
        **kw,
    )
    previous = read(path) if path.exists() else {}
    if value != {k: v for k, v in previous.items() if k != "since"}:
        put(path, dict(value, since=now()))
        print(now(), state, kw, flush=True)


def arm_args(binding, bits):
    return [
        "--data",
        str(B),
        "--also",
        str(A),
        "--bits",
        str(bits),
        "--recipe",
        binding["recipe"],
        "--keep-states",
        "all",
    ]


def arm_output(bits):
    return WORK / f"table_{bits}"


def footprint(path):
    return sum(
        p.stat().st_blocks * 512
        for p in path.rglob("*")
        if p.is_file() and not p.is_symlink()
    )


def budgets(adm, tokens):
    # Allow for address-space overhead and reserve disk for both traces and evaluations.
    return dict(
        ram=(
            math.ceil(max(adm["admitted_bytes"], adm["resource_plan_bytes"]) / GIB) + 1
        )
        * GIB,
        disk=adm["disk_bytes_for_all_states"]
        + 4 * tokens
        + (adm["states_to_keep"] + 2) * (32 << 20)
        + GIB,
    )


def activate(binding, lock):
    command = snapshot(binding)
    t = binding["b_train_tokens"]
    existing = read(ACTIVATION) if ACTIVATION.exists() else None
    if existing is not None:
        require(existing["binding"] == binding, "Active experiment binding changed")
    else:
        require(
            all(not arm_output(b).exists() for b in BITS),
            "Unbound production output exists",
        )
    room(3 * GIB, 2 * GIB)
    verify_arrays()
    # Run the current attested implementation on generated tokens before production.
    probe = WORK / (
        "probe_"
        + binding["core_sha256"][CORE]
        + "_"
        + binding["core_sha256"][MIXER]
        + ".json"
    )
    if not probe.exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/e79_station_probe.py"),
                "--receipt",
                str(probe),
            ],
            check=True,
            cwd=ROOT,
            pass_fds=(lock.fileno(),),
        )
    report = read(probe)
    require(
        report["passed"] is True
        and report["code_sha256"] == binding["core_sha256"]
        and report["probe_sha256"] == sha(ROOT / "scripts/e79_station_probe.py"),
        "Fixed core failed station interruption/replay",
    )
    # The attested CLI checks the streams and calculates the layout without fitting.
    plan = read(PUBLIC / "shape_plan.json")["arrays"][
        binding["recipe"].removesuffix("r")
    ]
    admissions = {}
    resources = {}
    commands = {}
    for bits in BITS:
        args = arm_args(binding, bits)
        room(3 * GIB, 0)
        stdout = subprocess.check_output(
            [sys.executable, str(command), "admit", *args],
            cwd=ROOT,
            pass_fds=(lock.fileno(),),
            timeout=1200,
        )
        adm = json.loads(stdout)
        require(
            adm["states_to_keep"]
            == len({1 << k for k in range(20, 29)} | {50_000_000, t})
            and adm["state_bytes"] == plan[str(bits)]["state_bytes"]
            and adm["resource_plan_bytes"] >= adm["admitted_bytes"]
            and adm["disk_bytes_for_all_states"]
            >= adm["state_bytes"] * (adm["states_to_keep"] + 2),
            "Incomplete real admission",
        )
        k = str(bits)
        admissions[k] = adm
        resources[k] = budgets(adm, t)
        commands[k] = [
            sys.executable,
            str(command),
            "run",
            *args,
            "--out",
            str(arm_output(bits)),
            "--max-gb",
            str(math.ceil(resources[k]["ram"] / GIB)),
        ]
    activation = dict(
        binding=binding,
        admissions=admissions,
        resources=resources,
        commands=commands,
        verified_probe_sha256=sha(probe),
        created=existing["created"] if existing is not None else now(),
    )
    if existing is not None:
        require(
            existing == activation,
            "Saved activation differs from freshly derived commands or costs",
        )
        return activation
    # Save the measured costs while waiting for RAM and disk, without binding a run.
    put(WORK / "admission.json", activation)
    return activation


def run_arms(plan, lock):
    resources = plan["resources"]
    for bits in BITS:
        out = arm_output(bits)
        if (out / "finished.json").exists():
            done = read(out / "finished.json")
            cfg = read(out / "run.json")
            rows = [
                json.loads(line)
                for line in (out / "measurements.jsonl").read_bytes().splitlines()
            ]
            n = plan["binding"]["b_train_tokens"]
            points = sorted({1 << k for k in range(20, 29)} | {50_000_000, n})
            require(
                cfg["keep_states"] == "all"
                and cfg["points"] == points
                and cfg["data_setting"] == "B"
                and cfg["also"]["data_setting"] == "A"
                and cfg["manifest_sha256"]
                == plan["binding"]["receipt_sha256"][
                    str((B / "manifest.json").relative_to(ROOT))
                ]
                and cfg["also"]["manifest_sha256"]
                == plan["binding"]["receipt_sha256"][
                    str((A / "manifest.json").relative_to(ROOT))
                ]
                and cfg["code_sha256"]
                == {
                    name: plan["binding"]["core_sha256"][name] for name in (CORE, MIXER)
                }
                and cfg["operations"]["operations_per_token"] > 0
                and [r["tokens"] for r in rows] == points
                and (out / "train_bits.f32").stat().st_size == 4 * n
                and done["binding"]
                == sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
                and done["ledger_sha256"] == sha(out / "measurements.jsonl"),
                "Invalid run binding, trace or evaluation ledger",
            )
            for row in rows:
                stem = f"at_{row['tokens']}"
                state = out / "states" / stem
                progress = read(state / "progress.json")
                require(
                    progress["binding"] == row["binding"] == done["binding"]
                    and progress["digest"] == row["state_digest"]
                    and all(
                        (state / name).is_file() for name in progress["files_sha256"]
                    )
                    and row == read(out / "evals" / (stem + ".json"))
                    and row["eval_sha256"] == sha(out / "evals" / (stem + ".npz")),
                    "Incomplete kept state or evaluation at " + stem,
                )
            require(
                done["bits"] == bits
                and done["recipe"] == plan["binding"]["recipe"]
                and done["train_tokens"] == plan["binding"]["b_train_tokens"]
                and done["smoke_test"] is False
                and done["evaluations"]
                == plan["admissions"][str(bits)]["states_to_keep"],
                "Invalid completion receipt",
            )
            continue
        k = str(bits)
        remaining = sum(
            max(0, resources[str(b)]["disk"] - footprint(arm_output(b))) for b in BITS
        )
        room(
            resources[k]["ram"]
            if ACTIVATION.exists()
            else max(r["ram"] for r in resources.values()),
            remaining,
        )
        require(gates() == plan["binding"], "Admission bindings changed before launch")
        require(other_run() is None, "Another E79 process is running")
        if not ACTIVATION.exists():
            require(
                all(not arm_output(b).exists() for b in BITS),
                "Unbound run appeared during admission",
            )
            put(ACTIVATION, plan)
        with (WORK / f"table_{bits}.log").open("a") as log:
            proc = subprocess.Popen(
                plan["commands"][k],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
            status(
                "training", bits=bits, child=proc.pid, recipe=plan["binding"]["recipe"]
            )
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        if (
                            available() < visual_reserve()
                            or shutil.disk_usage(WORK).free < visual_reserve()
                        ):
                            proc.terminate()
                            proc.wait()
                            raise Waiting(
                                "Paused E79 for visual RAM/disk reserve; resume from verified state"
                            )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        if proc.returncode in (-signal.SIGTERM, -signal.SIGHUP, -signal.SIGKILL):
            retry = WORK / f"table_{bits}_retry.json"
            latest = max(
                (
                    p.stat().st_mtime_ns
                    for p in (out / "states").glob("*/progress.json")
                ),
                default=0,
            )
            prior = read(retry) if retry.exists() else {}
            attempts = (
                prior["attempts"] + 1 if prior.get("checkpoint_ns") == latest else 1
            )
            put(
                retry,
                dict(
                    at=now(),
                    signal=-proc.returncode,
                    attempts=attempts,
                    checkpoint_ns=latest,
                ),
            )
            if attempts <= 2:
                raise Waiting(
                    f"Interrupted table {bits}; resuming retained checkpoints"
                )
        if proc.returncode or not (out / "finished.json").is_file():
            raise RuntimeError(
                f"table {bits} stopped with {proc.returncode}; see {log.name}"
            )
        # Validate the just-written receipt on the next iteration before any successor.
        return False
    return True


def owner():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = None
        while True:
            try:
                require(
                    not (WORK / "failure.json").exists(),
                    "Previous execution failure recorded; inspect failure.json",
                )
                binding = gates()
                require(
                    other_run() is None, "Another E79 learner/admission process exists"
                )
                if plan is None or plan["binding"] != binding:
                    # A previous verified activation cannot be superseded by polling.
                    plan = activate(binding, lock)
                if run_arms(plan, lock):
                    status("complete", activation_sha256=sha(ACTIVATION))
                    return
                continue
            except (
                Waiting,
                FileNotFoundError,
                KeyError,
                TypeError,
                json.JSONDecodeError,
            ) as exc:
                status("queued", reason=str(exc))
            except (
                subprocess.SubprocessError,
                RuntimeError,
                OSError,
                ValueError,
            ) as exc:
                put(WORK / "failure.json", dict(at=now(), detail=str(exc)))
                status("held", reason=str(exc))
            time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "status"])
    args = parser.parse_args()
    if args.action == "status":
        print((WORK / "status.json").read_text())
    else:
        env_setup()
        owner()
