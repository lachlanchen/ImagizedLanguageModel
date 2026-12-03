"""Replay the public opening-choice PNG CLI on the first released source and the band."""

from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.etym.audit_discourse_coverage import read, require, save, sha

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/opening_choice"
MODEL = ROOT / "models/visual_opening_choice"
FIT_SHA = "0b8eacd63d90e6f76baa77bf734c29fb1f37eadb4f13e54920eb5c1d02bbebbc"


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    env = os.environ | dict(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    require(sha(PUBLIC / "fit.json") == FIT_SHA, "Changed published fit")
    fit = read(PUBLIC / "fit.json")
    require(sha(MODEL / "model.pkl") == fit["weights"], "Changed model")
    inputs = {
        k: fit["files"][k]
        for k in ("predictions.json", "answers.zip", "source_freeze.json")
    }
    for k, h in inputs.items():
        require(sha(PUBLIC / k) == h, "Changed published " + k)
    ledger = read(PUBLIC / "predictions.json")
    cases = (ledger["held"][0], ledger["band"])
    require(
        [r["id"] for r in cases] == ["wikisplit/test/257", "band/33075"],
        "Changed replay cases",
    )
    checks = []
    with ZipFile(PUBLIC / "answers.zip") as z, TemporaryDirectory() as td:
        stage = Path(td)
        for r in cases:
            src = stage / (r["source"] + ".png")
            src.write_bytes(z.read(src.name))
            require(sha(src) == r["source"], "Changed source PNG")
            for arm in ("choice", "no_bank"):
                dest = stage / (arm + "-" + src.name)
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.write_visual_opening_choice",
                    str(src),
                    str(dest),
                ]
                if arm == "no_bank":
                    cmd.append("--no-bank")
                subprocess.run(
                    cmd, check=True, cwd=ROOT, env=env, stdout=subprocess.DEVNULL
                )
                h = r["arms"][arm]["image"]
                actual = dest.read_bytes()
                require(
                    actual == z.read(h + ".png") and sha256(actual).hexdigest() == h,
                    "CLI bytes differ",
                )
                checks.append(
                    dict(
                        id=r["id"],
                        arm=arm,
                        source_sha256=r["source"],
                        png_sha256=h,
                        bytes=len(actual),
                        groups=r["arms"][arm]["groups"],
                    )
                )
        source_hash = cases[0]["source"]
        example = MODEL / "examples/wikisplit_257.png"
        example.parent.mkdir(exist_ok=True)
        if example.exists():
            require(sha(example) == source_hash, "Conflicting example")
        else:
            example.write_bytes((stage / (source_hash + ".png")).read_bytes())
    record = dict(
        checks=checks,
        weights=fit["weights"],
        model_bytes=(MODEL / "model.pkl").stat().st_size,
        cpu_cores=len(os.sched_getaffinity(0)),
        native_threads=1,
        fit_sha256=FIT_SHA,
        release_files=inputs,
        script_sha256=sha(Path(__file__)),
        cli_sha256=sha(ROOT / "scripts/write_visual_opening_choice.py"),
        versions={k: version(k) for k in ("scikit-learn", "numpy", "scipy", "Pillow")},
    )
    out = PUBLIC / "cli_replay.json"
    if out.exists():
        require(read(out) == record, "Replay differs from published receipt")
    else:
        save(out, record)
    print(f"{len(checks)} exact CLI PNG matches: {out}")


if __name__ == "__main__":
    main()
