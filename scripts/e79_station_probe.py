"""Interrupt the real E79 core on generated tokens; compare with a fresh uninterrupted process."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/e79_station"
CORE = "scripts/e79_learner_over_like_text.py"
SOURCES = (CORE, "ilm/mixer.py", "ilm/__init__.py")


def sha(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def run_probe(receipt):
    import numpy as np

    binding = {p: sha(ROOT / p) for p in SOURCES}
    root = WORK / "probes" / binding[CORE][:12]
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(79)
    arrays = {
        k: rng.integers(0, 48, size=n, dtype=np.int32)
        for k, n in (("train", 12288), ("dev", 512), ("test", 512))
    }
    info = dict(
        scope="Generated integer symbols only, including both nominal held intervals.",
        code_sha256=binding,
        probe_sha256=sha(Path(__file__)),
        seed=79,
        steps={},
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        box = Path(tmp)
        for path in SOURCES:
            (box / path).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / path, box / path)
            assert sha(box / path) == binding[path]
        data = box / "data"
        data.mkdir()
        manifest = dict(setting="synthetic", smoke_test=True, sha256={})
        for k, x in arrays.items():
            np.save(data / (k + "_tokens.npy"), x)
            manifest["sha256"][k + "_tokens"] = sha256(x.tobytes()).hexdigest()
            manifest[k + "_tokens"] = manifest[k + "_characters"] = len(x)
        (data / "manifest.json").write_text(json.dumps(manifest))
        info["synthetic_sha256"] = manifest["sha256"]
        args = [
            "run",
            "--data",
            str(data),
            "--bits",
            "9",
            "--signs",
            "48",
            "--line-end",
            "1",
            "--dim",
            "4",
            "--pairs-bits",
            "6",
            "--recipe",
            "e78r",
            "--first-doubling",
            "12",
            "--step",
            "1024",
            "--save-every",
            "2048",
            "--max-gb",
            "3",
            "--keep-states",
            "all",
        ]

        def invoke(name, cmd):
            path = root / (name + ".log")
            with path.open("w") as f:
                p = subprocess.run(
                    [sys.executable, *cmd],
                    cwd=box,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=420,
                )
            info["steps"][name] = dict(returncode=p.returncode, log_sha256=sha(path))
            return p.returncode

        # The failpoint is test-only. Send a real signal AFTER the core's original
        # checkpoint function has flushed, fsynced and renamed the first kept state.
        fault = (
            "import sys,os,signal;sys.path.insert(0,'scripts');import e79_learner_over_like_text as c\n"
            "save=c.save_state\ndef cut(m,folder,progress):\n save(m,folder,progress)\n"
            " if folder.name=='at_4096': os.kill(os.getpid(),signal.SIGTERM)\n"
            "c.save_state=cut\nc.main()"
        )
        resumed = box / "resumed"
        control = box / "control"
        interrupted = invoke("interrupt", ["-c", fault, *args, "--out", str(resumed)])
        state = resumed / "states/at_4096/progress.json"
        info["committed_interruption"] = (
            interrupted == -signal.SIGTERM and state.is_file()
        )
        if state.is_file():
            info["interrupted_state_digest"] = json.loads(state.read_bytes())["digest"]
        restart = invoke("resume", [CORE, *args, "--out", str(resumed)])
        plain = invoke("control", [CORE, *args, "--out", str(control)])
        comparisons = {}
        if restart == plain == 0:
            info["starts_after_restart"] = json.loads(
                (resumed / "finished.json").read_bytes()
            )["starts"]
            comparisons["train_bits"] = sha(control / "train_bits.f32") == sha(
                resumed / "train_bits.f32"
            )
            for t in (4096, 8192, 12288):
                statefile = f"states/at_{t}/progress.json"
                a, b = [
                    json.loads((d / statefile).read_bytes())["digest"]
                    for d in (control, resumed)
                ]
                comparisons[f"state_{t}"] = a == b
                with np.load(control / f"evals/at_{t}.npz") as x, np.load(
                    resumed / f"evals/at_{t}.npz"
                ) as y:
                    comparisons[f"arrays_{t}"] = set(x.files) == set(y.files) and all(
                        np.array_equal(x[k], y[k]) for k in x.files
                    )
                comparisons[f"replay_{t}"] = (
                    invoke(
                        f"replay_{t}",
                        [
                            CORE,
                            "replay",
                            "--out",
                            str(resumed),
                            "--data",
                            str(data),
                            "--at",
                            str(t),
                        ],
                    )
                    == 0
                )
        info["comparisons"] = comparisons
        info["passed"] = bool(
            info["committed_interruption"]
            and comparisons
            and all(comparisons.values())
            and info.get("starts_after_restart") == 2
        )
    receipt.parent.mkdir(exist_ok=True, parents=True)
    with receipt.open("x") as f:
        json.dump(info, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(info), flush=True)
    return info["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    # Cache the compiler only; the model and its output files start fresh.
    os.environ["NUMBA_CACHE_DIR"] = str(WORK / "numba-cache")
    sys.exit(0 if run_probe(args.receipt) else 1)
