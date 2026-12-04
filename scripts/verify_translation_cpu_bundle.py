"""Replay the native visual translator with only its deployment files mounted."""

import argparse
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("models/visual_translation_writer")
MODULES = (
    "ilm/visual_lm/usage_writer.py",
    "ilm/visual_lm/translation_writer.py",
    "ilm/visual_lm/translation_memory.py",
    "ilm/visual_lm/usage_planner.py",
    "ilm/visual_lm/duan_page.py",
    "scripts/write_visual_usage.py",
    "scripts/write_visual_translation.py",
    "scripts/translate_visual_text.py",
    "scripts/etym/prepare_kaikki_chinese_senses.py",
    "scripts/etym/prepare_duan_commentary.py",
)
WEIGHTS = ("architecture.json", "output.json", "ink.bin.gz", "writer.safetensors")
BANK = ("vectors.f16.npy", "surfaces.json.gz")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay():
    bubblewrap = shutil.which("bwrap")
    if not bubblewrap:
        raise RuntimeError("Linux bubblewrap is required for the isolated verification")
    runtime = Path(sys.prefix).resolve()
    bindings = [Path(p) for p in MODULES] + [MODEL / "genuine" / p for p in WEIGHTS]
    with TemporaryDirectory() as prepared:
        output = Path(prepared)
        cmd = [
            bubblewrap,
            "--unshare-net",
            "--die-with-parent",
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
            "--bind",
            str(output),
            "/output",
            "--dir",
            "/app",
        ]
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "PYTHONNOUSERSITE",
            "PYTHONDONTWRITEBYTECODE",
        ):
            cmd.extend(("--setenv", key, "1"))
        cmd.extend(("--setenv", "HOME", "/tmp", "--setenv", "CUDA_VISIBLE_DEVICES", ""))
        # A Python environment may override selected wheels in its user site.
        cmd.extend(("--setenv", "PYTHONPATH", "/wheels"))
        for name in (
            "numpy",
            "pandas",
            "scipy",
            "sklearn",
            "torch",
            "regex",
            "PIL",
            "fontTools",
            "safetensors",
            "joblib",
        ):
            spec = find_spec(name)
            if spec is None:
                continue
            pkg = Path(spec.origin).resolve().parent
            if pkg.is_relative_to(runtime):
                continue
            cmd.extend(("--ro-bind", str(pkg), "/wheels/" + name))
            wheel = {"PIL": "pillow", "sklearn": "scikit_learn"}.get(name, name.lower())
            for lib in pkg.parent.glob(wheel + ".libs"):
                cmd.extend(("--ro-bind", str(lib), "/wheels/" + lib.name))
        # Normal namespace packages resolve only the public inference modules mounted here.
        for rel in bindings:
            cmd.extend(("--ro-bind", str(ROOT / rel), str(Path("/app") / rel)))
        memory = [MODEL / "memory" / p for p in BANK]
        checks = []
        for name, text in (
            ("utterance", "他一言不發，默默離開了會場。"),
            ("speaking", "他直言這個計畫還不成熟。"),
        ):
            example = ROOT / MODEL / "examples/yan" / name
            for mode, interface in (("free", "png"), ("hybrid", "text")):
                run = cmd.copy()
                if interface == "png":
                    run.extend(("--ro-bind", str(example / "source.png"), "/input.png"))
                    args = [
                        "scripts.write_visual_translation",
                        "--source",
                        "/input.png",
                    ]
                else:
                    for rel in memory + [MODEL / "readback.json"]:
                        run.extend(
                            ("--ro-bind", str(ROOT / rel), str(Path("/app") / rel))
                        )
                    args = [
                        "scripts.translate_visual_text",
                        text,
                        "--input-png",
                        "/output/source.png",
                        "--readback",
                        "/output/answer.json",
                    ]
                run.extend(
                    (
                        "--chdir",
                        "/app",
                        sys.executable,
                        "-m",
                        *args,
                        "--mode",
                        mode,
                        "--output",
                        "/output/answer.png",
                    )
                )
                call = subprocess.run(run, capture_output=True, text=True)
                if call.returncode:
                    raise RuntimeError(call.stderr.strip())
                expected = json.loads((example / (mode + ".json")).read_bytes())
                actual_hash = digest(output / "answer.png")
                if (
                    actual_hash != digest(example / (mode + ".png"))
                    or call.stdout.strip() != f"{expected['stop']} {expected['length']}"
                ):
                    raise ValueError("Native output or termination differs")
                if interface == "text":
                    readback = json.loads((output / "answer.json").read_bytes())
                    if digest(output / "source.png") != digest(
                        example / "source.png"
                    ) or any(
                        readback[k] != expected[k]
                        for k in ("text", "uncertain", "stop", "length")
                    ):
                        raise ValueError("Typed input or optical readback differs")
                checks.append(
                    dict(
                        example=name,
                        interface=interface,
                        mode=mode,
                        png=actual_hash,
                        stop=expected["stop"],
                        length=expected["length"],
                    )
                )
    return dict(
        files={
            str(p): digest(ROOT / p)
            for p in [*bindings, *memory, MODEL / "readback.json"]
        },
        student_bytes=sum(
            (ROOT / MODEL / "genuine" / p).stat().st_size for p in WEIGHTS
        ),
        optional_memory_bytes=sum((ROOT / p).stat().st_size for p in memory),
        checks=checks,
        network_namespace="isolated",
        cuda_devices="none",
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
