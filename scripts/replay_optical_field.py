"""Replay fixed CPU predictions from archived image inputs and check the normal CLI."""

import json
import subprocess
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
from ilm.visual_lm.optical_field import FieldWriter
from ilm.visual_lm.portable_writer import save_grid
from scripts.audit_optical_field_output import SAMPLES
from scripts.evaluate_optical_field import ARCHIVE, LIMIT
from scripts.evaluate_passage_selector import read_array
from scripts.prepare_optical_field import EVID, WORK, put, sha
from scripts.write_optical_field import pictured_prefix


def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(20261202)
    rows = np.sort(np.r_[0, rng.choice(np.arange(1, 1024), 19, replace=False)])
    checks = {}
    outputs = []
    with ZipFile(ARCHIVE) as z, ZipFile(SAMPLES) as s:
        inputs = read_array(z, "given/input-pixels")
        for arm in ("counts", "all_counts", "short", "long"):
            writer = FieldWriter(arm)
            prefixes = [pictured_prefix(writer.alphabet, inputs[i]) for i in rows]
            for seed in [0, 6101, 6102, 6103, 6104] if arm == "long" else [0]:
                archive, key = (s, str(seed)) if seed else (z, arm)
                offsets = read_array(archive, key + "/offsets")
                raw = read_array(archive, key + "/pixels")
                out, lens = writer.generate(
                    prefixes, LIMIT, float(seed != 0), seed, rows
                )
                for j, i in enumerate(rows):
                    expected = raw[offsets[i] : offsets[i + 1]]
                    ok = np.array_equal(
                        writer.alphabet.cells[out[j, : lens[j]]], expected
                    )
                    outputs.append(
                        {"arm": arm, "seed": seed, "row": int(i), "exact": bool(ok)}
                    )
                if arm == "long" and seed in (0, 6101):
                    path = WORK / "first-input.png"
                    save_grid(inputs[0].tobytes(), path)
                    dest = WORK / ("cli-" + str(seed) + ".png")
                    expected = WORK / ("expected-" + str(seed) + ".png")
                    save_grid(raw[offsets[0] : offsets[1]].tobytes(), expected)
                    args = [
                        "--arm",
                        "long",
                        "--seed",
                        str(seed),
                        "--temperature",
                        str(float(seed != 0)),
                        "--limit",
                        str(LIMIT),
                        "--output",
                        str(dest),
                    ]
                    prefix = json.loads((WORK / "test.json").read_text())[0]["prefix"]
                    for name, source in (
                        ("image", ["--image", str(path), "--cells", "256"]),
                        ("typed", ["--text", prefix]),
                    ):
                        subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "scripts.write_optical_field",
                                *source,
                                *args,
                            ],
                            check=True,
                            capture_output=True,
                        )
                        with Image.open(dest) as a, Image.open(expected) as b:
                            checks[name + str(seed)] = bool(
                                np.array_equal(np.asarray(a), np.asarray(b))
                            )
    result = {
        "streams": outputs,
        "matched": sum(k["exact"] for k in outputs),
        "cli": checks,
        "archive": sha(ARCHIVE.read_bytes()),
        "samples": sha(SAMPLES.read_bytes()),
    }
    put(EVID / "replay.json", result)
    if result["matched"] != len(outputs) or not all(checks.values()):
        raise RuntimeError("CPU replay differs; inspect the receipt")
    print("Exact streams:", result["matched"], "CLI:", checks)


if __name__ == "__main__":
    main()
