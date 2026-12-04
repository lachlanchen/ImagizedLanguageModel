"""Replay the public assisted router for the first selected line in each split."""

import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.bind_tla_glossary_routing import OUT as ROUTING
from scripts.score_tla_glossary_cost import QWEN, ROUTE_SHA, load
from scripts.etym import tla_translation_data as data


def replay(teacher_sha):
    routes = load(ROUTING / "plan.json", ROUTE_SHA)
    teacher = load(QWEN / "freeze.json", teacher_sha)
    for name, h in teacher["files"].items():
        if data.file_hash(QWEN / name) != h:
            raise ValueError("Changed writer release")
    results = []
    with TemporaryDirectory() as temp, ZipFile(QWEN / "raw.zip") as raw:
        root = Path(temp)
        for split, prefix in (("dev", ""), ("test", "test_")):
            route = routes["cases"][split][0]
            ledger = load(
                QWEN / (prefix + "emissions.json"),
                teacher["files"][prefix + "emissions.json"],
            )
            row = ledger["cases"][0]
            if row["id"] != route["id"] or route["branch"] != "qwen":
                raise ValueError("Unexpected first source or frozen routing branch")
            directory = root / split
            directory.mkdir()
            dest = directory / "output"
            dest.mkdir()
            src = directory / "input.png"
            arm = row["arms"]["context"]
            with ZipFile(QWEN / (prefix + "pixels.zip")) as pixels:
                source = pixels.read(route["source"] + ".png")
                if data.H(source) != route["source"]:
                    raise ValueError("Changed query")
                src.write_bytes(source)
                wire = {k: arm[k] for k in ("status", "http", "seconds", "error")}
                wire["body64"] = base64.b64encode(raw.read(arm["http_member"])).decode(
                    "ascii"
                )
                (dest / "attempt.json").write_bytes(
                    data.dump(dict(request_sha256=arm["request_sha256"]))
                )
                (dest / "wire.json.gz").write_bytes(
                    gzip.compress(data.dump(wire), mtime=0)
                )
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.translate_tla_glossary_assisted",
                        "--source",
                        str(src),
                        "--out-dir",
                        str(dest),
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES="",
                        OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1",
                    ),
                )
                expected = {
                    "answer.png": pixels.read(arm["png"] + ".png"),
                    "answer.utf8": raw.read(arm["utf8_member"]),
                    "request.json": raw.read(arm["request_member"]),
                    "response.http": raw.read(arm["http_member"]),
                }
                if any((dest / n).read_bytes() != b for n, b in expected.items()):
                    raise ValueError("CLI byte mismatch")
                trace = json.loads((dest / "route.json").read_bytes())
                status = json.loads((dest / "result.json").read_bytes())
                if (
                    any(v != route[k] for k, v in trace.items())
                    or status["stop"] != arm["stop"]
                ):
                    raise ValueError("CLI routing or stop mismatch")
                results.append(
                    dict(
                        id=row["id"],
                        source=route["source"],
                        split=split,
                        route=trace,
                        stop=status["stop"],
                        hashes={n: data.H(b) for n, b in expected.items()},
                    )
                )
    receipt = dict(
        route_sha256=ROUTE_SHA,
        teacher_sha256=teacher_sha,
        software_sha256={
            str(p.relative_to(data.ROOT)): data.file_hash(p)
            for p in [
                Path(__file__).resolve(),
                data.ROOT / "scripts/translate_tla_glossary_assisted.py",
                data.ROOT / "scripts/write_tla_glossary.py",
            ]
        },
        cases=results,
    )
    out = ROUTING / "replay.json"
    b = data.dump(receipt) + b"\n"
    if out.exists() and out.read_bytes() != b:
        raise ValueError("Published replay differs")
    if not out.exists():
        out.write_bytes(b)
    return data.H(b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-sha256", required=True)
    print(replay(parser.parse_args().teacher_sha256))
