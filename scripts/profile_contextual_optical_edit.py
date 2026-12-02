"""Independent, byte-verified, one-core image-to-image latency on a frozen corpus."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/contextual_optical_edit"
RESULT = ROOT / "references/evidence/contextual_optical_edit"
ARMS = ("copy", "always", "rule", "context")


def worker(arm):
    from PIL import Image
    import PIL
    import numpy as np
    import torch
    from ilm.visual_lm.optical_rewrite import OpticalRewrite
    from ilm.visual_lm.contextual_rewrite import ContextualRewrite

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rules = ROOT / "models/grounded_optical_rewrite/rules.zip"
    gates = ROOT / "models/contextual_optical_edit"
    files = ([] if arm == "copy" else [rules]) + (
        [gates / (arm + ".npz")] if arm in ("rule", "context") else []
    )
    jobs = []
    with ZipFile(WORK / "inputs.zip") as archive:
        for row in json.loads((WORK / "ledger.json").read_bytes())[:128]:
            assert row["case"].startswith("wiki/")
            jobs.append(
                (archive.read(row["case"] + "/page.png"), row["arms"][arm]["png"])
            )
    assert len(jobs) == 128
    t = time.perf_counter_ns()
    editor = (
        None
        if arm == "copy"
        else (
            OpticalRewrite(rules)
            if arm == "always"
            else ContextualRewrite(rules, gates, arm)
        )
    )
    load_ms = (time.perf_counter_ns() - t) * 1e-6

    def replay(blob):
        with Image.open(BytesIO(blob)) as im:
            src = im.convert("L")
        out = editor.rewrite(src)[0] if editor else src
        stream = BytesIO()
        out.save(stream, format="PNG", compress_level=1)
        return stream.getvalue()

    for blob, h in jobs[:3]:
        assert sha256(replay(blob)).hexdigest() == h
    times = []
    for blob, h in jobs:
        t = time.perf_counter_ns()
        pred = replay(blob)
        times.append((time.perf_counter_ns() - t) * 1e-6)
        assert sha256(pred).hexdigest() == h
    return dict(
        pages=len(times),
        verified_sha256=len(times),
        input_bytes=sum(len(b) for b, _ in jobs),
        model_bytes=sum(p.stat().st_size for p in files),
        load_ms=load_ms,
        p50_ms=float(np.median(times)),
        p95_ms=float(np.quantile(times, 0.95)),
        pages_s=1000 * len(times) / sum(times),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        python=platform.python_version(),
        torch=torch.__version__,
        pillow=PIL.__version__,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=ARMS)
    a = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if a.worker:
        print(json.dumps(worker(a.worker)))
        return
    dest = RESULT / "cpu_profile.json"
    if dest.exists():
        raise FileExistsError(dest)
    variables = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    env = {**os.environ, **{k: "1" for k in variables}, "CUDA_VISIBLE_DEVICES": ""}
    measurements = {}
    for arm in ARMS:
        report = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "scripts.profile_contextual_optical_edit",
                "--worker",
                arm,
            ],
            env=env,
        )
        measurements[arm] = json.loads(report)
    cpu = next(
        s.partition(":")[2].strip()
        for s in Path("/proc/cpuinfo").read_text().splitlines()
        if s.startswith("model name")
    )
    dest.write_text(json.dumps(dict(cpu=cpu, arms=measurements), indent=2) + "\n")
    print(json.dumps({k: v["p50_ms"] for k, v in measurements.items()}))


if __name__ == "__main__":
    main()
