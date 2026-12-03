"""Recount the punctuation intervention from the original pixels and decoder actions."""

import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / "references/evidence/discofuse_paired_writer/terminal"
DICTIONARY = ROOT / "artifacts/discofuse_paired_writer/dictionary-transfer"
WORK = ROOT / "artifacts/discourse_terminal_ink"
VERSIONS = ("native", "closed", "attached", "detached")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pixels(blob):
    with Image.open(BytesIO(blob)) as image:
        return np.array(image.convert("L"))


def ink_runs(canvas):
    height, width = canvas.shape
    assert height % 32 == width % 32 == 0
    runs = []
    for y in range(0, height, 32):
        word = []
        for x in range(0, width, 32):
            tile = canvas[y : y + 32, x : x + 32]
            if tile.min() < 255:
                word.append(tile.tobytes())
            elif word:
                runs.append(tuple(word))
                word = []
        if word:
            runs.append(tuple(word))
    return runs


def verify():
    data = json.loads((WORK / "result.json").read_bytes())
    trace_blob = (WORK / "traces.json").read_bytes()
    assert digest(trace_blob) == data["traces_sha256"]
    assert digest((WORK / "pixels.zip").read_bytes()) == data["pixels_sha256"]
    traces = json.loads(trace_blob)
    wiki = json.loads((HELD / "held-index.json").read_bytes())[:32]
    wiki = {f"wiki/{case['id']}": case["versions"][0] for case in wiki}
    original_traces = json.loads((DICTIONARY / "emissions.json").read_bytes())["ledger"]
    dictionary = {
        r["case"]: r["trace"] for r in original_traces if r["arm"] == "paired"
    }
    cases = data["cases"]
    assert (
        len(cases) == 80
        and {r["case"] for r in cases} == wiki.keys() | dictionary.keys()
    )
    seen = set()
    counts = {}
    with ZipFile(WORK / "pixels.zip") as archive, ZipFile(
        HELD / "held-images.zip"
    ) as held, ZipFile(DICTIONARY / "answers.zip") as old:
        for row in cases:
            case = row["case"]
            native_source = (
                held.read(wiki[case]["source"])
                if case in wiki
                else old.read(f"{case}/reader.png")
            )
            native_answer = (
                held.read(wiki[case]["paired"])
                if case in wiki
                else old.read(f"{case}/paired.png")
            )
            ink = {}
            for version in VERSIONS:
                measured = row["versions"][version]
                name = f"{case}/{measured['stored_as']}"
                seen.add(name)
                source = archive.read(f"{name}-source.png")
                answer = archive.read(f"{name}-answer.png")
                assert digest(source) == measured["source_sha256"]
                assert digest(answer) == measured["answer_sha256"]
                if version == "native":
                    assert np.array_equal(pixels(native_source), pixels(source))
                    assert np.array_equal(pixels(native_answer), pixels(answer))
                ink[version] = ink_runs(pixels(source))
                image = pixels(answer)
                occupied = (image.reshape(-1, 32, image.shape[1]) != 255).any(
                    axis=(1, 2)
                )
                groups = int(np.count_nonzero(occupied & ~np.r_[False, occupied[:-1]]))
                actions = traces[name]["trace"]
                if version == "native" and case in dictionary:
                    # Local word addresses may differ when the order of evaluation changes.
                    assert [min(a, 0) for a in actions] == [
                        min(a, 0) for a in dictionary[case]["trace"]
                    ]
                stopped = actions[-1] == -1
                boundaries = actions.count(-2)
                assert -1 not in actions[:-1] and all(a >= -2 for a in actions)
                assert len(actions) == measured["steps"] and (
                    stopped or len(actions) == 100
                )
                assert (
                    stopped == measured["stopped"] and boundaries == measured["breaks"]
                )
                assert (stopped and groups == 2) == measured["two_groups_and_stop"]
                key = (row["panel"], version)
                result = counts.setdefault(key, Counter())
                result.update(
                    pages=1,
                    stopped=stopped,
                    any_break=boundaries > 0,
                    two_groups_and_stop=groups == 2 and stopped,
                    changed=ink[version] != ink["native"],
                )
                if case in wiki:
                    exact = stopped and np.array_equal(
                        image, pixels(held.read(wiki[case]["target"]))
                    )
                    assert exact == measured["exact"]
                    result.update(exact=exact)
            assert len(ink["detached"][-1]) == 1
            assert ink["attached"][:-1] == ink["detached"][:-2]
            assert ink["attached"][-1] == ink["detached"][-2] + ink["detached"][-1]
            for version in ("attached", "detached"):
                assert sum(ink[version], ()) == sum(ink["closed"], ())
            assert ink["native"] == ink["closed"] or (
                ink["native"][:-1] == ink["closed"][:-1]
                and ink["native"][-1] == ink["closed"][-1][:-1]
            )
        assert len(archive.namelist()) == len(seen) * 2
    assert seen == traces.keys() and len(seen) == data["unique_decodes"]
    panels = {}
    for (panel, version), count in counts.items():
        assert dict(count) == data["panels"][panel]["counts"][version]
        panels.setdefault(panel, {})[version] = dict(count)
    return dict(
        cases=len(cases),
        source_answer_pairs=len(seen),
        comparisons=len(cases) * len(VERSIONS),
        native_outputs_reproduced=len(cases),
        pixel_and_trace_counts=panels,
        result_sha256=digest((WORK / "result.json").read_bytes()),
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    print(json.dumps(verify(), indent=2))
