"""Replay the packaged PNG CLI and check every frozen program against its instructions."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
import numpy as np

from scripts import run_duan_program as run


def native_keys(blob):
    if not blob:
        raise ValueError("Empty PNG file")
    invert = bytes(reversed(range(256)))
    with Image.open(BytesIO(blob)) as im:
        if im.format != "PNG" or im.mode != "L" or im.width % 32 or im.height % 32:
            raise ValueError("Unexpected PNG")
        if im.getextrema() == (255, 255):
            if im.size != (32, 32):
                raise ValueError("Noncanonical white PNG")
            return []
        out = []
        for y in range(0, im.height, 32):
            padding = False
            for x in range(0, im.width, 32):
                tile = im.crop((x, y, x + 32, y + 32))
                if tile.getextrema() == (255, 255):
                    padding = True
                else:
                    if padding:
                        raise ValueError("Interior padding")
                    out.append(sha256(tile.tobytes().translate(invert)).hexdigest())
    return out


def selected(cases):
    groups = {}
    for i, c in enumerate(cases):
        a = c["arms"]
        groups.setdefault("first_" + a["learned"]["field_mode"], i)
        if a["learned"]["png"] != a["exchanged"]["png"]:
            groups.setdefault("first_exchange_change", i)
        if a["learned"]["program_index"] != a["exchanged"]["program_index"]:
            groups.setdefault("first_exchange_program_change", i)
    return groups


def verify_selection(model, row, keys, frequencies):
    """Compare each selected index to an exhaustive count-vector argmax."""
    local = np.zeros_like(frequencies)
    for i in model.neighbours(tuple(keys[row["source"]])):
        for program, count in model.on_lemma[i].items():
            local[program] += count
    total = int(frequencies.sum())
    # Bound the integer arithmetic before using fixed-width vectors.
    if 2 * (total + 32) ** 3 >= 2**63:
        raise ValueError("Counts exceed exact replay arithmetic")
    numerator = local * total + 4 * frequencies
    denominator = (int(local.sum()) + 4) * total
    lemma = int(numerator.argmax())
    global_index = int(frequencies.argmax())

    def conditional(field):
        counts = np.zeros_like(frequencies)
        if field:
            for program, count in model.on_ending.get(field[-1], {}).items():
                counts[program] = count
        scores = numerator * (int(counts.sum()) + 32) + denominator * counts
        index = int(scores.argmax())
        return index, [int(scores[index]), 2 * denominator * (int(counts.sum()) + 16)]

    learned = conditional(keys[row["field"]])
    exchange = conditional(keys[row["exchanged_field"]])
    choices = {
        "learned": learned,
        "exchanged": exchange,
        "slot_swap": learned,
        "lemma_only": (lemma, [32 * int(numerator[lemma]), 32 * denominator]),
        "global": (global_index, [int(frequencies[global_index]), total]),
    }
    for arm, (index, score) in choices.items():
        record = row["arms"][arm]
        if (index, score) != (record["program_index"], record["selection_score"]):
            raise ValueError("Full-distribution selection disagrees with native arm")


def replay(expected, directory):
    if run.digest(directory / "freeze.json") != expected:
        raise ValueError("Freeze checksum mismatch")
    pins = run.bindings()
    fit = json.loads((run.MODEL.parent / "fit.json").read_bytes())
    if fit["model_sha256"] != run.digest(run.MODEL) or fit[
        "programs_sha256"
    ] != run.digest(run.MODEL.parent / "programs.jsonl.gz"):
        raise ValueError("Changed checkpoint or program catalogue")
    run.verify_seal(directory, fit, pins)
    catalogue = list(run.bank.read_rows(run.MODEL.parent / "programs.jsonl.gz"))
    model = run.cli.restore()
    frequencies = np.array([p["count"] for p in catalogue], dtype=np.int64)
    cases = json.loads((directory / "emissions.json").read_bytes())["cases"]
    groups = selected(cases)
    examples = []
    normal = Counter()
    touched = set()
    with ZipFile(directory / "pixels.zip") as z, TemporaryDirectory() as work:
        tmp = Path(work)
        keys = {}
        for name in z.namelist():
            raw = z.read(name)
            h = sha256(raw).hexdigest()
            if name != h + ".png" or h in keys:
                raise ValueError("Bad original member")
            keys[h] = native_keys(raw)
        for row in cases:
            verify_selection(model, row, keys, frequencies)
            touched.update([row["source"], row["field"], row["exchanged_field"]])
            for arm, v in row["arms"].items():
                touched.add(v["png"])
                if keys[v["png"]] != v["sequence"]:
                    raise ValueError("Output ledger/pixel mismatch")
                if arm == "prior":
                    continue
                p = catalogue[v["program_index"]]
                if (
                    p["index"] != v["program_index"]
                    or p["sha256"] != v["program_sha256"]
                ):
                    raise ValueError("Different learned program")
                actual = keys[
                    row[
                        "exchanged_field"
                        if arm in ("slot_swap", "exchanged")
                        else "field"
                    ]
                ]
                out = []
                slots = []
                for key in p["instructions"]:
                    if key is None:
                        slots.append(len(out))
                        out.extend(actual or p["fallback"])
                    else:
                        out.append(key)
                mode = ("copied" if actual else "fallback") if slots else "literal"
                if (out, slots, mode) != (
                    v["sequence"],
                    v["slot_positions"],
                    v["field_mode"],
                ):
                    raise ValueError("Program execution mismatch")
                normal[arm] += 1
        if touched != set(keys):
            raise ValueError("Unreferenced archived image")
        for i in sorted(set(groups.values())):
            row = cases[i]
            for f in ("source", "field", "exchanged_field"):
                (tmp / (f + ".png")).write_bytes(z.read(row[f] + ".png"))
            for arm, v in row["arms"].items():
                command = [
                    sys.executable,
                    "-m",
                    "scripts.write_duan_program",
                    "--lemma",
                    str(tmp / "source.png"),
                    "--field",
                    str(tmp / "field.png"),
                    "--exchanged-field",
                    str(tmp / "exchanged_field.png"),
                    "--arm",
                    arm,
                    "--output",
                    str(tmp / "answer.png"),
                ]
                line = subprocess.check_output(command, cwd=run.ROOT, text=True).strip()
                if line != f"{v['stop']} {len(v['sequence'])} {v['field_mode']}" or (
                    tmp / "answer.png"
                ).read_bytes() != z.read(v["png"] + ".png"):
                    raise ValueError("Released CLI differs from frozen output")
            examples.append(
                dict(
                    index=i,
                    id=row["id"],
                    roles=[k for k, j in groups.items() if i == j],
                    arms={a: v["png"] for a, v in row["arms"].items()},
                )
            )
    return dict(
        freeze_sha256=expected,
        model_sha256=fit["model_sha256"],
        distinct_pngs=len(keys),
        checked_program_executions=dict(normal),
        checked_full_distribution_argmaxes=sum(normal.values()),
        cli_calls=len(cases[0]["arms"]) * len(examples),
        examples=examples,
        all_cli_png_bytes_and_stops_match=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--emission-dir", type=Path, default=run.PUBLIC)
    p.add_argument("--output", type=Path, default=run.PUBLIC / "replay.json")
    args = p.parse_args()
    result = replay(args.freeze_sha256, args.emission_dir)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        target = Path(tmp) / "replay.json"
        run.save(target, result)
        target.replace(args.output)
    print("CLI replays:", result["cli_calls"])
