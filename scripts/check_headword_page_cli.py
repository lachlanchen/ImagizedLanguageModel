"""Replay the four head-to-page arms on the original first FIT head in fresh CPU processes."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "models/derivative_head_reader/examples/starkly"
ORIGINAL = ROOT / "references/evidence/derivative_head_frontend/replay.json"
CHECK = """
import json, resource, runpy, sys
output, module, preload = sys.argv[1:4]
sys.argv = [module] + sys.argv[4:]
if preload == "1":
    import ilm.derivative_head_reader
runpy.run_module(module, run_name="__main__", alter_sys=True)
with open(output,"w") as f:
    json.dump(dict(torch_loaded="torch" in sys.modules,
                   old_namespace_loaded="ilm.visual_lm" in sys.modules,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),f)
"""


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prior = json.loads(ORIGINAL.read_bytes())
    original_head = EXAMPLE / "head.png"
    assert sha(original_head) == prior["input_sha256"]
    # Alternate the ordering of the two otherwise identical joint runs.
    order = [
        ("joint", False, False),
        ("joint", True, False),
        ("literal", False, False),
        ("program", False, False),
        ("nearest", False, False),
        ("program", False, True),
        ("joint", True, False),
        ("joint", False, False),
    ]
    measurements = []
    analysis = {}
    with TemporaryDirectory() as td:
        for i, (arm, preload, legacy) in enumerate(order):
            out = Path(td) / str(i)
            audit = Path(td) / f"runtime-{i}.json"
            module = (
                "scripts.read_derivative_head" if legacy else "scripts.define_from_head"
            )
            command = [
                sys.executable,
                "-c",
                CHECK,
                str(audit),
                module,
                str(int(preload)),
                str(original_head),
                "--arm",
                arm,
                "--out-dir",
                str(out),
            ]
            t = perf_counter()
            proc = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
            wall = perf_counter() - t
            runtime = json.loads(audit.read_bytes())
            needs_old = arm in {"program", "nearest"} or preload
            assert (
                runtime["torch_loaded"] == needs_old
                and runtime["old_namespace_loaded"] == needs_old
            )
            result = json.loads((out / "analysis.json").read_bytes())
            assert json.loads(proc.stdout) == result and result["page_status"] == "ok"
            assert result["writer"] is None and not (out / "answer.png").exists()
            expected_arm = "nearest" if arm == "nearest" else "program"
            expected = prior["arms"][expected_arm]["cli"]
            assert (
                result["files"] == expected["files"]
                and result["base_sense"] == expected["base_sense"]
            )
            assert (out / "head.png").read_bytes() == original_head.read_bytes()
            assert (out / "page.png").read_bytes() == (
                EXAMPLE / (expected_arm + ".png")
            ).read_bytes()
            if arm in ("program", "nearest"):
                assert result["analysis"] == expected["analysis"]
            if not legacy:
                assert result["writer_status"] == "not_requested"
                assert result == analysis.setdefault(arm, result)
            measurements.append(
                dict(
                    arm=arm,
                    module=module,
                    preload_old_namespace=preload,
                    process_wall_s=wall,
                    **runtime,
                )
            )
    paths = [
        ORIGINAL,
        original_head,
        EXAMPLE / "program.png",
        EXAMPLE / "nearest.png",
        ROOT / "scripts/define_from_head.py",
        ROOT / "scripts/read_derivative_head.py",
        ROOT / "scripts/define_derivative.py",
        ROOT / "ilm/derivative_head_reader.py",
        ROOT / "ilm/derivative_base_sense.py",
        ROOT / "ilm/pictured_head_analysis.py",
        ROOT / "models/pictured_head_analysis/fit.json",
        ROOT / "models/pictured_head_analysis/rules.json.gz",
        Path(__file__).resolve(),
    ]
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    receipt = dict(
        selection=prior["selection"],
        fit_id=prior["source_id"],
        measurements=measurements,
        arms=analysis,
        conditions="Serial fresh processes, same original FIT input, warm filesystem. Preload imports the former head reader before invoking the identical joint path.",
        affinity=sorted(os.sched_getaffinity(0)),
        cpu_max=(cg / "cpu.max").read_text().strip(),
        memory_max=(cg / "memory.max").read_text().strip(),
        swap_max=(cg / "memory.swap.max").read_text().strip(),
        bindings={str(k.relative_to(ROOT)): sha(k) for k in paths},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(measurements))


if __name__ == "__main__":
    main()
