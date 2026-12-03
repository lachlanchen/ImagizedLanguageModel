"""Replay both usages of the first and last frozen head through fresh CPU CLI processes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

RELEASE = Path("references/evidence/visual_usage_writer")
OUT = Path("references/evidence/visual_usage_replay/receipt.json")


def load_member(archive, digest, path):
    raw = archive.read(digest + ".png")
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Invalid image bytes")
    path.write_bytes(raw)
    return path


def run(freeze_sha):
    data = (RELEASE / "freeze.json").read_bytes()
    if sha256(data).hexdigest() != freeze_sha:
        raise ValueError("Unrecognized freeze")
    freeze = json.loads(data)
    for name, digest in freeze["files"].items():
        if sha256((RELEASE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed release file {name}")
    for name in (
        "models/visual_usage_writer/writer.safetensors",
        "scripts/write_visual_usage.py",
        "ilm/visual_lm/usage_writer.py",
    ):
        if sha256(Path(name).read_bytes()).hexdigest() != freeze["bindings"][name]:
            raise ValueError(f"Changed production file {name}")
    cases = json.loads((RELEASE / "emissions.json").read_bytes())["cases"]
    records = []
    with ZipFile(RELEASE / "pixels.zip") as archive, TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for case in [cases[0], cases[-1]]:
            head = load_member(archive, case["head"], folder / "head.png")
            options = [
                load_member(archive, c["png"], folder / f"candidate{i}.png")
                for i, c in enumerate(case["candidates"])
            ]
            for example in case["examples"]:
                query = load_member(archive, example["png"], folder / "usage.png")
                for mode in ("conditioned", "blind_free", "calibrated"):
                    cmd = [
                        sys.executable,
                        "-m",
                        "scripts.write_visual_usage",
                        "--head",
                        str(head),
                        "--example",
                        str(query),
                        "--mode",
                        mode,
                        "--output",
                        str(folder / "reply.png"),
                        "--trace",
                        str(folder / "trace.json"),
                        "--threads",
                        "1",
                    ]
                    if mode == "calibrated":
                        for candidate in options:
                            cmd.extend(["--candidate", str(candidate)])
                        expected = example["choices"][mode]
                    else:
                        expected = example["free"][
                            "head_only" if mode == "blind_free" else mode
                        ]
                    subprocess.run(cmd, check=True, capture_output=True, text=True)
                    trace = json.loads((folder / "trace.json").read_bytes())
                    observed = sha256((folder / "reply.png").read_bytes()).hexdigest()
                    ok = observed == expected["png"] and all(
                        expected[k] == trace[k] for k in expected if k != "png"
                    )
                    records.append(
                        dict(
                            head=case["id"],
                            example=example["id"],
                            mode=mode,
                            expected=expected,
                            actual_png=observed,
                            actual_stop=trace["stop"],
                            actual_length=trace["length"],
                            matches=ok,
                        )
                    )
    result = dict(
        freeze_sha256=freeze_sha,
        cases_in_release=len(cases),
        selection="First and last head, both examples, separate CPU subprocess per mode",
        checks=records,
        exact=sum(r["matches"] for r in records),
    )
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with OUT.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(result["exact"], "/", len(records), "CLI outputs replay exactly")
    if result["exact"] != len(records):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    run(parser.parse_args().freeze_sha256)
