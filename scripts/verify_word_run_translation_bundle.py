"""Replay six original author demonstrations using only the word writer's deployment files."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.verify_translation_cpu_bundle import ROOT, digest

ORIGINAL = Path("models/visual_translation_writer/examples/yan")
GENUINE = Path("models/visual_word_run_translation")
PERMUTED = Path("models/visual_word_run_translation_permuted")
EXAMPLES = GENUINE / "examples/yan"
ASSETS = (
    "architecture.json",
    "writer.safetensors",
    "runs.json",
    "ink.bin.gz",
    "output.json",
)
MODULES = tuple(
    Path(k)
    for k in (
        "ilm/visual_lm/word_run_translation.py",
        "ilm/visual_lm/translation_writer.py",
        "ilm/visual_lm/usage_writer.py",
        "scripts/write_visual_usage.py",
        "scripts/write_visual_word_run_translation.py",
    )
)
MODES = (
    (GENUINE, 1, "genuine_one"),
    (GENUINE, 4, "genuine_four"),
    (PERMUTED, 4, "permuted_four"),
)


def isolated():
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Linux bubblewrap required")
    runtime = Path(sys.prefix).resolve()
    cmd = [
        bwrap,
        "--die-with-parent",
        "--unshare-net",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(runtime),
        str(runtime),
        "--dir",
        "/app",
        "--chdir",
        "/app",
    ]
    for key, value in dict(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH="/wheels",
        HOME="/tmp",
        CUDA_VISIBLE_DEVICES="",
    ).items():
        cmd.extend(("--setenv", key, value))
    for name in ("numpy", "torch", "PIL", "safetensors"):
        package = Path(find_spec(name).origin).resolve().parent
        if package.is_relative_to(runtime):
            continue
        cmd.extend(("--ro-bind", str(package), "/wheels/" + name))
        for lib in package.parent.glob(("pillow" if name == "PIL" else name) + ".libs"):
            cmd.extend(("--ro-bind", str(lib), "/wheels/" + lib.name))
    return cmd


def verify():
    base = isolated()
    files = {}
    checks = []
    model_bytes = {}
    for model, passes, mode in MODES:
        cmd = base.copy()
        receipt = json.loads((ROOT / model / "fit.json").read_bytes())
        model_bytes[model.name] = 0
        for rel in (*MODULES, *(model / k for k in ASSETS)):
            path = ROOT / rel
            h = digest(path)
            files[str(rel)] = dict(sha256=h, bytes=path.stat().st_size)
            if rel.parent == model:
                if receipt["files"][rel.name] != h:
                    raise ValueError("Changed terminal asset")
                model_bytes[model.name] += path.stat().st_size
            cmd.extend(("--ro-bind", str(path), str(Path("/app") / rel)))
        for name in ("utterance", "speaking"):
            source = ORIGINAL / name / "source.png"
            expected = ROOT / EXAMPLES / name
            with TemporaryDirectory() as tmp:
                out = Path(tmp)
                run = cmd + [
                    "--ro-bind",
                    str(ROOT / source),
                    "/input.png",
                    "--bind",
                    tmp,
                    "/output",
                    sys.executable,
                    "-m",
                    "scripts.write_visual_word_run_translation",
                    "--model",
                    str(model),
                    "--source",
                    "/input.png",
                    "--output",
                    "/output/answer.png",
                    "--trace",
                    "/output/trace.json",
                    "--passes",
                    str(passes),
                ]
                subprocess.run(run, check=True, stdout=subprocess.PIPE)
                image = digest(out / "answer.png")
                trace = digest(out / "trace.json")
                if image != digest(expected / (mode + ".png")) or trace != digest(
                    expected / (mode + ".json")
                ):
                    raise ValueError("CPU sandbox differs on " + name + " " + mode)
                t = json.loads((out / "trace.json").read_bytes())
                checks.append(
                    dict(
                        source=str(source),
                        source_sha256=digest(ROOT / source),
                        model=model.name,
                        passes=passes,
                        png_sha256=image,
                        trace_sha256=trace,
                        stop=t["stop"],
                        length=t["length"],
                    )
                )
    return dict(
        files=files,
        model_bytes=model_bytes,
        project_code_bytes=sum(files[str(k)]["bytes"] for k in MODULES),
        checks=checks,
        network_namespace="isolated",
        gpu_devices="none",
        torch_threads=1,
        dependencies="Installed Python environment and system libraries mounted read-only",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    opts = parser.parse_args()
    report = json.dumps(verify(), indent=2) + "\n"
    if opts.receipt:
        opts.receipt.write_text(report)
    else:
        print(report, end="")
