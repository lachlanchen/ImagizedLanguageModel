"""Repeat the three public CPU sign writers on the first source of each frozen roster."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.etym import obimd_gap_data as data

RELEASE = data.ROOT / "references/evidence/obimd_sign_pair"
OUT = data.ROOT / "references/evidence/obimd_pair_cli_replay"
MODEL = data.ROOT / "models/obimd_pair_writer"
PREPARATION_SHA256 = "60e98f256138a52949c900bf17e2bb1c65cc4a1468e086cfd3b47d118c4bcd25"
FIT_SHA256 = "32b683d572b6c5bb488426f9d7b82fe7a1106feb88e905b024ef1c3e899fcc16"
MODES = ("learned", "optical_count", "position_frequency")


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def load_release(freeze_sha):
    freeze = RELEASE / "freeze.json"
    verify(data.file_hash(freeze) == freeze_sha, "External joint release SHA differs")
    seal = data.read_json(freeze)
    pins = seal["bindings"]
    for path, expected in (
        (data.RECEIPT, PREPARATION_SHA256),
        (MODEL / "fit.json", FIT_SHA256),
    ):
        verify(
            pins[str(path.relative_to(data.ROOT))] == expected,
            "Unexpected fit or preparation",
        )
    for relative, expected in pins.items():
        verify(
            data.file_hash(data.ROOT / relative) == expected,
            f"Changed binding {relative}",
        )
    for name, expected in seal["files"].items():
        verify(
            data.file_hash(RELEASE / name) == expected, f"Changed release file {name}"
        )
    return seal


def verify_drawn(raw, labels, exemplars):
    with Image.open(BytesIO(raw)) as im:
        verify(
            im.format == "PNG" and im.size == (128, 64) and im.mode == "L",
            "Invalid predicted pair",
        )
        for i, sign in enumerate(labels):
            chip = im.crop((64 * i, 0, 64 * (i + 1), 64))
            target = Image.frombytes("1", (64, 64), exemplars[sign])
            verify(
                chip.tobytes()
                == target.convert("L").point(lambda p: 255 - p).tobytes(),
                "Output differs from first native TRAIN exemplar",
            )


def replay_case(split, prefix, stage, exemplars, env):
    case = data.read_json(RELEASE / (prefix + "emissions.json"))["cases"][0]
    source = next(data.inputs(split))
    verify(
        (source.id, source.mask_start, source.length, data.digest(source.png))
        == (case["id"], case["mask"], case["length"], case["source"]),
        "Unexpected first source",
    )
    directory = stage / split
    directory.mkdir()
    source_path = directory / "source.png"
    source_path.write_bytes(source.png)
    arms = {}
    with ZipFile(RELEASE / (prefix + "pixels.zip")) as archive:
        verify(
            archive.read(case["source"] + ".png") == source.png,
            "Frozen source bytes differ",
        )
        for mode in MODES:
            output = directory / (mode + ".png")
            trace = directory / (mode + ".json")
            argv = [
                sys.executable,
                "-m",
                "scripts.write_obimd_pair",
                "--source",
                str(source_path),
                "--mask",
                str(source.mask_start),
                "--model",
                str(MODEL),
                "--mode",
                mode,
                "--output",
                str(output),
                "--trace",
                str(trace),
            ]
            run = subprocess.run(
                argv, cwd=data.ROOT, env=env, check=True, stdout=subprocess.PIPE
            )
            reference = dict(case["arms"][mode])
            expected_sha = reference.pop("png")
            verify(
                data.read_json(trace) == json.loads(run.stdout) == reference,
                f"{split}/{mode} trace differs from published rankings or scores",
            )
            raw = output.read_bytes()
            verify(
                data.digest(raw) == expected_sha
                and archive.read(expected_sha + ".png") == raw,
                f"{split}/{mode} answer bytes differ",
            )
            verify_drawn(raw, reference["labels"], exemplars)
            arms[mode] = {
                "png_sha256": expected_sha,
                "trace_sha256": data.file_hash(trace),
                "joint_ranks": len(reference["top_pairs"]),
                "marginal_ranks": [len(r) for r in reference["topk"]],
            }
    return dict(
        id=source.id,
        piece=source.piece,
        group=source.group,
        line=source.line,
        component=source.component,
        positions=source.positions,
        mask_start=source.mask_start,
        source_png_sha256=case["source"],
        arms=arms,
    )


def replay(freeze_sha):
    seal = load_release(freeze_sha)
    exemplars = data.exemplars()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    with TemporaryDirectory(dir=OUT.parent) as root:
        stage = Path(root) / "replay"
        stage.mkdir()
        cases = {
            split: replay_case(split, prefix, stage, exemplars, env)
            for split, prefix in (("dev", ""), ("test", "test_"))
        }
        receipt = dict(
            freeze_sha256=freeze_sha,
            fit_sha256=FIT_SHA256,
            preparation_sha256=PREPARATION_SHA256,
            replay_code_sha256=data.file_hash(Path(__file__)),
            cli_sha256=seal["bindings"]["scripts/write_obimd_pair.py"],
            cases=cases,
            cpu_cli_processes=6,
            matching_output_pngs=6,
            matching_full_traces=6,
            algorithm="First source in each source-only roster, one fresh CPU CLI process per native mode. "
            "PNG bytes and all fields of the parsed trace must match the joint release exactly.",
        )
        (stage / "receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        if OUT.exists():
            verify(
                {
                    p.relative_to(stage): data.file_hash(p)
                    for p in stage.rglob("*")
                    if p.is_file()
                }
                == {
                    p.relative_to(OUT): data.file_hash(p)
                    for p in OUT.rglob("*")
                    if p.is_file()
                },
                "Replay differs from previous publication",
            )
        else:
            stage.rename(OUT)
    print(data.file_hash(OUT / "receipt.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze-sha256", required=True)
    replay(ap.parse_args().freeze_sha256)
