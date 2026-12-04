"""Replay three native CLI modes on the first reserved source, without reference annotations."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image
from scripts.etym import tla_word_reading_data as data

PUBLIC = data.PUBLIC.parent / "tla_word_reading"
OUTPUT = data.PUBLIC.parent / "tla_word_reading_cli_replay"
MODEL = data.ROOT / "models/tla_contextual_reader"
PREP_SHA = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"
FIT_SHA = "7e435e4be1ff6fb000996fbe4e3bcdd15ff540f5ed1e95d86afc6d71127bc1fb"
RESERVATION_SHA = "87682d5921f91e1caa76048b6218aa8b86c1ed4c528640a39090bf0ce1627f95"


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def verify_bound(directory, pins):
    for rel, expected in pins.items():
        path = directory / rel
        assert (
            path.resolve().is_relative_to(directory)
            and data.file_hash(path) == expected
        ), rel


def run(freeze_sha):
    seal = PUBLIC / "freeze.json"
    assert data.file_hash(seal) == freeze_sha
    info = json.loads(seal.read_bytes())
    assert {PREP_SHA, FIT_SHA, RESERVATION_SHA} <= set(info["bindings"].values())
    verify_bound(data.ROOT, info["bindings"])
    verify_bound(PUBLIC, info["files"])
    fit = json.loads((MODEL / "fit.json").read_bytes())
    verify_bound(data.ROOT, fit["bindings"])
    verify_bound(MODEL, fit["files"])

    line = next(data.inputs())
    emitted = next(data.records(PUBLIC / "emissions.jsonl.gz"))
    assert (line.id, line.component, line.png_sha256) == (
        emitted["id"],
        emitted["component"],
        emitted["source"],
    )
    with TemporaryDirectory(dir=PUBLIC.parent) as work:
        stage = Path(work) / "replayed"
        stage.mkdir()
        source_file = stage / "source.png"
        with ZipFile(PUBLIC / "pixels.zip") as archive:
            assert archive.read(emitted["source"] + ".png") == line.png
            source_file.write_bytes(line.png)
            with Image.open(BytesIO(line.png)) as strip:
                for w, rec in zip(line.words, emitted["words"], strict=True):
                    raw = archive.read(rec["focal_png"] + ".png")
                    assert raw == w.png and sha256(raw).hexdigest() == rec["focal_png"]
                    assert (
                        w.id == rec["id"]
                        and w.start == rec["start"]
                        and w.end == rec["end"]
                    )
                    with Image.open(BytesIO(raw)) as focus:
                        assert (
                            focus.tobytes()
                            == strip.crop((32 * w.start, 0, 32 * w.end, 32)).tobytes()
                        )
        modes = {}
        with ZipFile(stage / "cli_outputs.zip", "w") as archive:
            for mode in ("context", "focal", "majority"):
                out = Path(work) / (mode + ".json")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.read_tla_words",
                        "--model",
                        str(MODEL),
                        "--source",
                        str(source_file),
                        "--mode",
                        mode,
                        "--output",
                        str(out),
                    ],
                    cwd=data.ROOT,
                    check=True,
                    env={
                        **os.environ,
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1",
                    },
                )
                raw = out.read_bytes()
                actual = json.loads(raw)
                expected = dict(
                    mode=mode,
                    source_sha256=line.png_sha256,
                    words=[w["arms"][mode] for w in emitted["words"]],
                )
                assert canonical(actual) == canonical(expected), mode
                archive.writestr(ZipInfo(out.name), raw, compress_type=ZIP_DEFLATED)
                modes[mode] = dict(
                    cli_raw_json_sha256=sha256(raw).hexdigest(),
                    canonical_prediction_sha256=sha256(canonical(actual)).hexdigest(),
                    positions=len(actual["words"]),
                    candidate_records=sum(
                        len(w["candidates"]) for w in actual["words"]
                    ),
                )
        result = dict(
            freeze_sha256=freeze_sha,
            preparation_sha256=PREP_SHA,
            reservation_sha256=RESERVATION_SHA,
            fit_sha256=FIT_SHA,
            code_sha256=data.file_hash(__file__),
            selection="first line in the reserved source order",
            source_id=line.id,
            component=line.component,
            original_png_sha256=line.png_sha256,
            emission_bindings_authenticated=len(info["bindings"]),
            fit_bindings_authenticated=len(fit["bindings"]),
            full_cli_outputs_sha256=data.file_hash(stage / "cli_outputs.zip"),
            verified_modes=modes,
            verification="Whole restored results compared by canonical JSON bytes, including probabilities, addresses, dictionary entries, abstentions and joint MAP.",
            held_reference_access=False,
        )
        (stage / "replay.json").write_bytes(
            (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
        )
        if OUTPUT.exists():
            assert {p.name: data.file_hash(p) for p in OUTPUT.iterdir()} == {
                p.name: data.file_hash(p) for p in stage.iterdir()
            }
        else:
            stage.rename(OUTPUT)
    print(data.file_hash(OUTPUT / "replay.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    run(parser.parse_args().freeze_sha256)
