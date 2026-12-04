"""Replay the first original picture of each frozen cohort in an isolated CLI process."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data


def replay(native_sha):
    directory = data.NATIVE
    need = {s + ext for s in data.SPLITS for ext in (".emissions.jsonl.gz", ".pixels.zip")}
    seal = data.validate_release(directory, native_sha, need, {data.RECEIPT: data.PREPARATION_SHA256})
    docs = {}
    examples = {}
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        for split in data.SPLITS:
            with gzip.open(directory / (split + ".emissions.jsonl.gz"), "rt") as stream:
                first = json.loads(next(stream))
            arm = first["arms"]["masked"]
            original = next(data.inputs(split))
            if any(original[k] != first[k] for k in ("id", "group", "source")):
                raise ValueError("Wrong first source")
            with ZipFile(directory / (split + ".pixels.zip")) as images:
                page = images.read(first["source"] + ".png")
                expected = images.read(arm["png"] + ".png")
            if page != ink.source(*(original[k] for k in ink.FIELDS)):
                raise ValueError("Changed source bytes")
            src, dst, trace = (stage / name for name in ("request.png", "answer.png", "trace.json"))
            src.write_bytes(page)
            started = time.perf_counter()
            subprocess.run([sys.executable, "-m", "scripts.write_masked_definition", "--source", str(src),
                            "--output", str(dst), "--trace", str(trace)], check=True, cwd=data.ROOT,
                           env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                    CUDA_VISIBLE_DEVICES=""), stdout=subprocess.DEVNULL)
            elapsed = time.perf_counter() - started
            actual = json.loads(trace.read_bytes())
            if dst.read_bytes() != expected or any(actual[k] != arm[k] for k in ("text", "length", "stop", "trace")):
                raise ValueError("CLI output differs from the frozen writer")
            docs[split] = dict(id=first["id"], source=first["source"], answer=arm["png"],
                               stop=arm["stop"], text=arm["text"], cold_cli_seconds=elapsed)
            examples[split] = dict(source=page, answer=expected, trace=trace.read_bytes())
    out = data.NATIVE.parent / "visual_derivative_cli_replay"
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "replay"
        stage.mkdir()
        for split, example in examples.items():
            child = stage / split
            child.mkdir()
            for name, raw in example.items():
                (child / (name + (".json" if name == "trace" else ".png"))).write_bytes(raw)
        result = dict(freeze=native_sha, files=seal["files"], cases=docs)
        (stage / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(out)
    print(sha256((out / "replay.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha", required=True)
    replay(p.parse_args().native_sha)
