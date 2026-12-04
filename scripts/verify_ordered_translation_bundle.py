"""Replay both author-supplied native pictures in an offline CPU deployment."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.verify_translation_cpu_bundle import ROOT, digest

MODEL = Path("models/visual_block_translation")
ORIGINAL = Path("models/visual_translation_writer/examples/yan")
ASSETS = (
    "architecture.json",
    "codec.safetensors",
    "predictor.safetensors",
    "output.json",
    "ink.bin.gz",
)
MODULES = tuple(
    map(
        Path,
        (
            "ilm/visual_lm/ordered_block_translation.py",
            "ilm/visual_lm/translation_writer.py",
            "ilm/visual_lm/usage_writer.py",
            "scripts/write_visual_usage.py",
            "scripts/write_visual_block_translation.py",
        ),
    )
)


def replay():
    binary = shutil.which("bwrap")
    if not binary:
        raise RuntimeError("Linux bubblewrap required")
    runtime = Path(sys.prefix).resolve()
    rels = [MODEL / name for name in ASSETS] + list(MODULES)
    files = {
        str(p): dict(sha256=digest(ROOT / p), bytes=(ROOT / p).stat().st_size)
        for p in rels
    }
    receipt = json.loads((ROOT / MODEL / "fit.json").read_bytes())
    if any(receipt["files"][p] != files[str(MODEL / p)]["sha256"] for p in ASSETS):
        raise ValueError("Terminal artifact digest differs")
    cmd = [
        binary,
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
    for k, v in dict(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH="/wheels",
        HOME="/tmp",
        CUDA_VISIBLE_DEVICES="",
    ).items():
        cmd.extend(("--setenv", k, v))
    for pkg in ("PIL", "numpy", "torch", "safetensors"):
        spec = find_spec(pkg)
        path = Path(spec.origin).resolve().parent
        if not path.is_relative_to(runtime):
            cmd.extend(("--ro-bind", str(path), "/wheels/" + pkg))
            for lib in path.parent.glob(("pillow" if pkg == "PIL" else pkg) + ".libs"):
                cmd.extend(("--ro-bind", str(lib), "/wheels/" + lib.name))
    for rel in rels:
        cmd.extend(("--ro-bind", str(ROOT / rel), str(Path("/app") / rel)))
    checks = []
    for name in ("utterance", "speaking"):
        source = ORIGINAL / name / "source.png"
        expected = ROOT / MODEL / "examples/yan" / name
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            run = cmd + [
                "--ro-bind",
                str(ROOT / source),
                "/input.png",
                "--bind",
                tmp,
                "/output",
                sys.executable,
                "-m",
                "scripts.write_visual_block_translation",
                "--source",
                "/input.png",
                "--output",
                "/output/answer.png",
                "--trace",
                "/output/trace.json",
                "--blocks",
                "/output/blocks.npy",
            ]
            subprocess.run(run, check=True, stdout=subprocess.PIPE)
            hashes = {}
            for f in ("answer.png", "trace.json", "blocks.npy"):
                hashes[f] = digest(output / f)
                if hashes[f] != digest(expected / f):
                    raise ValueError(f"{name} {f} differs")
            trace = json.loads((output / "trace.json").read_bytes())
            checks.append(
                dict(
                    source=str(source),
                    source_sha256=digest(ROOT / source),
                    outputs=hashes,
                    stop=trace["stop"],
                    length=trace["length"],
                    blocks=trace["block_count"],
                )
            )
    return dict(
        model_fit_sha256=digest(ROOT / MODEL / "fit.json"),
        model_files_bytes=sum(files[str(MODEL / p)]["bytes"] for p in ASSETS),
        project_code_bytes=sum(files[str(p)]["bytes"] for p in MODULES),
        files=files,
        checks=checks,
        network_namespace="isolated",
        gpu_devices="none",
        torch_threads=1,
        platform="Linux bubblewrap, installed Python environment and system libraries",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    result = json.dumps(replay(), indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(result)
    else:
        print(result, end="")
