"""Restore each single-mode CPU bundle on the first authenticated source of each cohort."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from ilm.tla_contextual_reader import file_sha
from scripts.etym import tla_phrase_translation_data as data

ROOT = data.ROOT
MODEL = Path("models/tla_phrase_writer")
NEAREST = Path("models/tla_analogical_writer")
READER = Path("models/tla_contextual_reader")
RELEASE = ROOT / "references/evidence/tla_phrase_translation"
FREEZE = "49c238ced660013b0b7682eeccb01eb31a4fd27b358be1b75d0762a69eed16d7"


def verify(path, digest):
    if file_sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def dependencies(mode):
    paths = [
        Path("scripts/write_tla_phrases.py"),
        Path("ilm/__init__.py"),
        Path("ilm/tla_phrase_writer.py"),
        Path("ilm/tla_contextual_reader.py"),
        Path("ilm/visual_lm/tla_analogical_writer.py"),
        MODEL / "fit.json",
    ]
    paths.extend(
        NEAREST / k
        for k in ("fit.json", "source_index.npz", "german_ink.bin.gz", "bank.json.gz")
    )
    if mode != "nearest":
        paths.append(MODEL / "shared.json.gz")
        for arm in ("context", "ink") if mode == "all" else (mode,):
            paths.append(MODEL / (arm + ".json.gz"))
    if mode in ("context", "all"):
        paths.extend(READER / k for k in ("reader.json.gz", "fit.json"))
    return paths


def isolated(root, code, *args):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    # Isolated Python ignores PYTHONPATH and the working tree. Expose just this bundle.
    prefix = (
        "import sys; from pathlib import Path; sys.path.insert(0,str(Path.cwd())); "
    )
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", prefix + code, *map(str, args)],
        env=env,
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout


def run(scratch):
    verify(RELEASE / "freeze.json", FREEZE)
    seal = json.loads((RELEASE / "freeze.json").read_bytes())
    for root, pins in ((ROOT, seal["bindings"]), (RELEASE, seal["files"])):
        for name, digest in pins.items():
            verify(root / name, digest)
    cases = {}
    for split, prefix in (("dev", ""), ("test", "test_")):
        records = json.loads((RELEASE / (prefix + "emissions.json")).read_bytes())[
            "cases"
        ]
        source = next(data.inputs(split))
        record = records[0]
        if (len(records), record["id"], record["source"]) != (
            seal["cases"][split],
            source.id,
            sha256(source.png).hexdigest(),
        ):
            raise ValueError(f"First source differs on {split}")
        with ZipFile(RELEASE / (prefix + "pixels.zip")) as archive:
            if source.png != archive.read(record["source"] + ".png"):
                raise ValueError("Source archive differs from independent source API")
            answers = {}
            for mode in ("context", "ink", "nearest"):
                expected = record["arms"][mode]
                raw = archive.read(expected["png"] + ".png")
                if sha256(raw).hexdigest() != expected["png"]:
                    raise ValueError("Answer archive differs")
                answers[mode] = (expected, raw)
        cases[split] = source, answers
    result = dict(
        freeze_sha256=FREEZE,
        binding_count=len(seal["bindings"]),
        files=seal["files"],
        python=sys.version,
        packages={k: version(k) for k in ("numpy", "scipy", "Pillow")},
        affinity=sorted(os.sched_getaffinity(0)),
        modes={},
    )
    for mode in ("context", "ink", "nearest", "all"):
        root = scratch / mode
        paths = dependencies(mode)
        for path in paths:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            os.link(ROOT / path, root / path)
        loadcode = """from time import perf_counter
from ilm.tla_phrase_writer import PhraseWriter
t = perf_counter()
model = PhraseWriter.load(Path(sys.argv[1]),modes=None if sys.argv[2]=='all' else (sys.argv[2],))
assert 'torch' not in sys.modules
assert Path(sys.modules['ilm.tla_phrase_writer'].__file__).resolve().is_relative_to(Path.cwd())
print(perf_counter()-t)
"""
        seconds = float(isolated(root, loadcode, MODEL, mode))
        sizes = {str(p): (root / p).stat().st_size for p in paths}
        info = dict(
            bytes=sum(sizes.values()),
            files=sizes,
            model_bytes=sum(sizes[str(p)] for p in paths if p.parts[0] == "models"),
            fresh_restore_seconds=seconds,
            probes=[],
        )
        result["modes"][mode] = info
        if mode == "all":
            continue
        for split, (source, answers) in cases.items():
            expected, raw = answers[mode]
            (root / "source.png").write_bytes(source.png)
            t = monotonic()
            isolated(
                root,
                "import runpy;runpy.run_module('scripts.write_tla_phrases',run_name='__main__');assert 'torch' not in sys.modules",
                "--source",
                "source.png",
                "--model",
                MODEL,
                "--mode",
                mode,
                "--output",
                "answer.png",
                "--trace",
                "answer.json",
            )
            elapsed = monotonic() - t
            trace = json.loads((root / "answer.json").read_bytes())
            seq = data.native.words(trace.pop("sequence"))
            if (
                (root / "answer.png").read_bytes() != raw
                or seq != data.native.read(raw)
                or trace
                != {
                    k: expected[k]
                    for k in ("status", "stop", "length", "trace", "verbatim_train")
                }
            ):
                raise ValueError(f"Public CLI differs on {split}/{mode}")
            info["probes"].append(
                dict(
                    split=split,
                    id=source.id,
                    source_sha256=expected_source_sha(source),
                    png_sha256=expected["png"],
                    cli_json_sha256=file_sha(root / "answer.json"),
                    length=trace["length"],
                    stop=trace["stop"],
                    status=trace["status"],
                    cli_wall_seconds=elapsed,
                )
            )
    return result


def expected_source_sha(source):
    return sha256(source.png).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=ROOT / "artifacts", prefix="phrase-cli-") as temp:
        receipt = run(Path(temp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
