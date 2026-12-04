"""After a joint emission freeze, replay the first source of each cohort in fresh CPU CLI processes."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "references/evidence"
PUB = E / "tla_translation"
DATA = E / "tla_translation_data_64"
MODEL = ROOT / "models/tla_analogical_writer"


def hash_file(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(freeze_sha):
    if hash_file(PUB / "freeze.json") != freeze_sha:
        raise ValueError("Joint freeze digest differs")
    freeze = json.loads((PUB / "freeze.json").read_bytes())
    expected_files = {
        p + n for p in ("", "test_") for n in ("emissions.json", "pixels.zip")
    }
    if set(freeze["files"]) != expected_files:
        raise ValueError("Incomplete joint files")
    for name, h in freeze["files"].items():
        if hash_file(PUB / name) != h:
            raise ValueError("Changed archive " + name)
    for name, h in freeze["bindings"].items():
        p = (ROOT / name).resolve()
        if (
            not p.is_relative_to(ROOT)
            or p.is_relative_to(ROOT / "artifacts")
            or hash_file(p) != h
        ):
            raise ValueError("Invalid public binding " + name)
    records = []
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for split, prefix in (("dev", ""), ("test", "test_")):
            with gzip.open(DATA / (split + ".sources.jsonl.gz"), "rb") as f:
                first = json.loads(f.readline())
            row = json.loads((PUB / (prefix + "emissions.json")).read_bytes())["cases"][
                0
            ]
            if first["id"] != row["id"] or first["png_sha256"] != row["source"]:
                raise ValueError("First source differs from sealed release order")
            with ZipFile(DATA / (split + ".sources.zip")) as sources:
                source = sources.read(first["member"])
            if sha256(source).hexdigest() != row["source"]:
                raise ValueError("Original source digest differs")
            (dest / "source.png").write_bytes(source)
            with ZipFile(PUB / (prefix + "pixels.zip")) as archive:
                if archive.read(row["source"] + ".png") != source:
                    raise ValueError("Frozen source PNG changed")
                for arm, mode in (
                    ("learned", "edited"),
                    ("nearest", "retrieval"),
                    ("shuffled", "shuffled"),
                ):
                    expected = row["arms"][arm].copy()
                    now = monotonic()
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "scripts.write_tla_analogy",
                            "--model",
                            str(MODEL),
                            "--source",
                            str(dest / "source.png"),
                            "--mode",
                            mode,
                            "--output",
                            str(dest / "output.png"),
                            "--base-output",
                            str(dest / "base.png"),
                            "--trace",
                            str(dest / "trace.json"),
                        ],
                        cwd=ROOT,
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES="",
                            OPENBLAS_NUM_THREADS="1",
                            OMP_NUM_THREADS="1",
                            MKL_NUM_THREADS="1",
                        ),
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                    elapsed = monotonic() - now
                    for field, file in (
                        ("png", "output.png"),
                        ("base_png", "base.png"),
                    ):
                        h = expected.pop(field)
                        raw = (dest / file).read_bytes()
                        if (
                            sha256(raw).hexdigest() != h
                            or archive.read(h + ".png") != raw
                        ):
                            raise ValueError("Replayed image mismatch " + field)
                    if json.loads((dest / "trace.json").read_bytes()) != expected:
                        raise ValueError("Replayed full trace mismatch")
                    records.append(
                        dict(
                            split=split,
                            id=row["id"],
                            mode=mode,
                            source=row["source"],
                            answer=hash_file(dest / "output.png"),
                            base=hash_file(dest / "base.png"),
                            trace_sha256=hash_file(dest / "trace.json"),
                            status=expected["status"],
                            changed=expected["changed"],
                            length=expected["length"],
                            seconds=elapsed,
                        )
                    )
    return dict(
        freeze_sha256=freeze_sha,
        fit_sha256=hash_file(MODEL / "fit.json"),
        public_bindings_verified=len(freeze["bindings"]),
        files=freeze["files"],
        replays=records,
    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--freeze-sha256", required=True)
    args.add_argument("--out", type=Path, required=True)
    a = args.parse_args()
    result = verify(a.freeze_sha256)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(hash_file(a.out))


if __name__ == "__main__":
    main()
