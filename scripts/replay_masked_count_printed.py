"""Verify private printed-word inputs and public canvas answers using the original page CLI."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image

from ilm import derivative_ink as ink
from ilm import definition_count as native
from scripts.etym import affix_definition_data as data
from scripts.replay_definition_count_cli import manifest, run, write_json
from scripts.replay_printed_head_cli import BOOKS, PREP_SHA, recover

ROOT = data.ROOT
PUB = ROOT / "references/evidence"
PRINT = PUB / "printed_count_definition"
HEAD = PUB / "full_definition_count_cli"
PAGES = PUB / "unlisted_head_pages"
PRINT_SHA = "50621db73178062a13836df1ac5ea29f8eaefd57c102e010a0ef251edc17e0f8"
HEAD_SHA = "ffed9c02ba822c2966dda1c81257f90750f213bacfd16d4308f816d2a2420570"
PAGES_SHA = "3d472537166c2292be4465dbff0a76ff6f6a89245afc6871b564550791deacc9"
FIT_SHA = "e40e724e6c20a3bfff71883178d36e477d502172f1d47dec480ebba9147418f5"


def checked_files(folder, record, names):
    blobs = {name: (folder / name).read_bytes() for name in names}
    data.check(
        set(p.name for p in folder.glob("*.png")) == set(names)
        and {key: data.digest(value) for key, value in blobs.items()}
        == record["files"],
        "Different integrated output files",
    )
    return blobs


def verify_frames(folder, raw, text, trace):
    # Write only the chosen words into a blank image, in revealed order.
    # Whitespace and the hidden slots retain the original white background.
    words = text.split()
    lengths = [len(w) for w in words]
    starts = [sum(lengths[:j]) + j for j in range(len(words))]
    frames = sorted((folder / "steps").glob("*.png"))
    data.check(
        [p.name for p in frames] == [f"{i:02}.png" for i in range(len(words) + 1)],
        "Unexpected reveal frames",
    )
    with Image.open(BytesIO(raw)) as final:
        data.check(
            final.size == (len(text) * ink.WIDTH, ink.HEIGHT),
            "Unexpected output canvas",
        )
        canvas = Image.new("L", final.size, 255)
        for i, path in enumerate(frames):
            if i:
                step = trace[i - 1]
                j = step["position"]
                data.check(
                    step["key"] == native.key(words[j]).hex(),
                    "Incorrect committed word",
                )
                glyphs = ink.answer(words[j])
                with Image.open(BytesIO(glyphs)) as word:
                    canvas.paste(word, (starts[j] * ink.WIDTH, 0))
            if i == len(words):
                data.check(canvas.tobytes() == final.tobytes(), "Incomplete last frame")
                expected = raw
            else:
                stream = BytesIO()
                canvas.save(stream, format="PNG")
                expected = stream.getvalue()
            data.check(
                path.read_bytes() == expected, "Different reveal frame " + path.name
            )
    return [data.sha(p) for p in frames]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--private-demo", type=Path, default=ROOT / "artifacts/masked_count_book_demo"
    )
    ap.add_argument("--pdf-dir", type=Path, default=Path.home() / "Downloads")
    ap.add_argument("--output", type=Path, default=PUB / "masked_count_printed")
    a = ap.parse_args()
    if a.output.exists():
        ap.error("Use a fresh output directory")
    affinity = sorted(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[
        -1
    ].strip().lstrip("/")
    data.check(
        len(affinity) == 1
        and int((cg / "memory.max").read_text()) <= 2 * 1024**3
        and (cg / "memory.swap.max").read_text().strip() == "0",
        "CPU or memory limit differs",
    )
    start = perf_counter()
    printed = data.read(PRINT / "replay.json", PRINT_SHA)
    first = data.read(HEAD / "replay.json", HEAD_SHA)["cases"]["unlisted/first_missing"]
    optical = data.read(
        PUB / "printed_head_cli_replay/replay.json", printed["prior_cli_sha256"]
    )
    page_seal = data.read(PAGES / "freeze.json", PAGES_SHA)
    prep = data.read(PUB / "printed_derivative_heads/preparation.json", PREP_SHA)
    fit = ROOT / "models/masked_count_definition/fit.json"
    manifest(fit, FIT_SHA)
    code = [
        "scripts/define_with_canvas.py",
        "scripts/write_masked_count_definition.py",
        "scripts/sample_count_canvas.py",
        "ilm/indexed_count_canvas.py",
        "ilm/masked_count_definition.py",
        "scripts/define_from_head.py",
        "scripts/define_from_scan.py",
        "scripts/replay_masked_count_printed.py",
    ]
    bindings = {path: data.sha(ROOT / path) for path in code}
    for path, pin in [
        (PRINT / "replay.json", PRINT_SHA),
        (HEAD / "replay.json", HEAD_SHA),
        (PUB / "printed_head_cli_replay/replay.json", printed["prior_cli_sha256"]),
        (PUB / "printed_derivative_heads/preparation.json", PREP_SHA),
        (PAGES / "freeze.json", PAGES_SHA),
        (fit, FIT_SHA),
    ]:
        bindings[str(path.relative_to(ROOT))] = pin
    cases = {}
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for book in BOOKS:
            folder = a.private_demo / book
            demo = json.loads((folder / "answer.json").read_bytes())
            old = printed["cases"][book]
            prior = old["result"]
            addr = optical["cases"][book]["native"]
            loc = dict(
                **addr,
                width=addr["size"][0],
                height=addr["size"][1],
                png=old["source_sha256"],
                ordinal=addr["publisher_ordinal"],
            )
            crop, address = recover(book, loc, prep["editions"][book], a.pdf_dir)
            data.check(
                address == addr
                and crop == (a.private_demo / (book + ".png")).read_bytes()
                and data.digest(crop) == demo["source_sha256"] == old["source_sha256"],
                "Original crop differs",
            )
            data.check(
                all(
                    demo[k] == prior[k]
                    for k in ("analysis", "base_sense", "page_status")
                )
                and demo["input_type"] == "scan"
                and demo["mode"] == "infill",
                "Changed analysis or base sense",
            )
            names = ("head.png", "base.png", "affix.png", "page.png", "answer.png")
            blobs = checked_files(folder, demo, names)
            for key in ("head", "base", "affix"):
                data.check(
                    blobs[key + ".png"] == ink.answer(prior["analysis"][key]),
                    "Different field strip",
                )
            page_file = PRINT / book / "page.png"
            data.check(
                page_file.read_bytes() == blobs["page.png"]
                and data.sha(page_file) == prior["files"]["page.png"]
                and blobs["head.png"] == (PRINT / book / "head.png").read_bytes(),
                "Different verified input page",
            )
            out = Path(tmp) / book
            ordinary, seconds = run(
                [
                    sys.executable,
                    "-m",
                    "scripts.write_masked_count_definition",
                    str(page_file),
                    "--mode",
                    "infill",
                    "--out-dir",
                    str(out),
                ],
                ROOT,
                os.environ.copy(),
            )
            raw = (out / "answer.png").read_bytes()
            fields = (
                "text",
                "stop",
                "length",
                "planned_length",
                "length_probability",
                "trace",
                "mode",
            )
            data.check(
                ordinary == json.loads((out / "answer.json").read_bytes())
                and all(ordinary[k] == demo[k] for k in fields)
                and ordinary["image_sha256"] == data.digest(blobs["page.png"])
                and raw == blobs["answer.png"] == ink.answer(ordinary["text"])
                and data.digest(raw) == ordinary["answer_sha256"],
                "Comparison with ordinary CLI failed",
            )
            frame_hashes = verify_frames(
                folder, raw, ordinary["text"], ordinary["trace"]
            )
            (stage / (book + ".png")).write_bytes(raw)
            cases[book] = dict(
                address=address,
                id=old["id"],
                base_address=demo["base_sense"]["address"],
                source_sha256=demo["source_sha256"],
                files=demo["files"],
                integrated_json_sha256=data.sha(folder / "answer.json"),
                steps=frame_hashes,
                cli_seconds=seconds,
                **{k: ordinary[k] for k in fields},
            )
        folder = a.private_demo / "abstention"
        demo = json.loads((folder / "answer.json").read_bytes())
        source = (HEAD / "unlisted/first_missing/source.png").read_bytes()
        sealed = next(
            r
            for r in data.records(
                PAGES / "pages.jsonl.gz", page_seal["files"]["pages.jsonl.gz"]
            )
            if r["id"] == first["id"]
        )
        blobs = checked_files(folder, demo, ("head.png", "answer.png"))
        data.check(
            demo["input_type"] == "head"
            and demo["mode"] == "infill"
            and source == blobs["head.png"] == ink.answer(first["head"])
            and data.digest(source)
            == first["source"]
            == demo["source_sha256"]
            == sealed["head_png"]
            and demo["analysis"] == sealed["analysis"]
            and demo["page_status"] == sealed["page_status"] == "analysis_abstained"
            and sealed["page_png"] is None
            and demo["base_sense"] is None
            and demo["text"] == ""
            and demo["stop"] == first["answer"]["stop"] == "abstain"
            and demo["length"] == 0
            and demo["planned_length"] is None
            and demo["trace"] == []
            and not (folder / "steps").exists()
            and blobs["answer.png"] == ink.answer("")
            and data.digest(blobs["answer.png"]) == first["answer"]["png"],
            "Abstention differs",
        )
        (stage / "abstention.png").write_bytes(blobs["answer.png"])
        cases["abstention"] = dict(
            id=first["id"],
            source_sha256=first["source"],
            files=demo["files"],
            integrated_json_sha256=data.sha(folder / "answer.json"),
            page_status=demo["page_status"],
            text="",
            stop=demo["stop"],
            planned_length=None,
            length=0,
            steps=[],
            trace=[],
        )
        receipt = dict(
            bindings=bindings,
            cases=cases,
            affinity=affinity,
            memory_max=int((cg / "memory.max").read_text()),
            swap_max=0,
            seconds=perf_counter() - start,
        )
        write_json(stage / "receipt.json", receipt)
        stage.rename(a.output)
    print(data.sha(a.output / "receipt.json"))


if __name__ == "__main__":
    main()
