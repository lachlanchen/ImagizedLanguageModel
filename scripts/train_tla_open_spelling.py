"""Fit the registered sign-run and neighbor counts on original inner-FIT words."""

import argparse
import fcntl
import gc
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from ilm import tla_open_spelling as model
from ilm.tla_contextual_reader import Reader, encoded, file_sha
from scripts.qualify_tla_open_spelling import (
    DATA_SHA,
    PROTOCOL_SHA,
    OUTPUT as QUALIFICATION,
)
from scripts.train_tla_contextual_reader import resources

ROOT = model.ROOT
DEST = ROOT / "models/tla_open_spelling_reader"
DATA = "cd393c229a1e52a17036e8acdc2c1ca931c0ecedd5f4a39b6acb5f403e14dc24"
ROSTER = "c3cc75436cd1a465150d302e292885260d7414fd1c373df291683a3549977a0d"
QUAL = "94cd73021da1c55f48145b66ec8bef883a896d729c2b9d8c09ec7957a5d23d43"


def authenticate(data, prep, reservation):
    if (prep, reservation) != (DATA, ROSTER):
        raise ValueError("Wrong external source or assessment digest")
    pins = {}

    def pin(path, expected=None):
        path = ROOT / path
        h = file_sha(path)
        if expected and h != expected:
            raise ValueError("Changed binding " + str(path))
        pins[str(path.relative_to(ROOT))] = h

    pin(data.RECEIPT, DATA)
    pin(data.RESERVATION, ROSTER)
    pin(
        "references/evidence/tla_open_form_assessment/shortlist_reservation.json",
        "7843e56f7b541ffdf79744d0c9ffb96779f339eeb706e258d6cabdf2598d062b",
    )
    pin(
        "references/evidence/tla_open_form_qwen/reservation.json",
        "6e643ad791cee2f020540bb51b552743c98542bd15243cdaa440f8b4835765cb",
    )
    pin(QUALIFICATION, QUAL)
    if not json.loads(QUALIFICATION.read_bytes())["qualified"]:
        raise ValueError("Cross-spelling gate failed")
    pin("references/tla_open_spelling_protocol.md", PROTOCOL_SHA)
    pin(
        "references/tla_open_form_assessment_protocol.md",
        "748b18c6581200799f46720017572252a9e4326b9d87be76648180a74c184d9a",
    )
    prep = json.loads(data.RECEIPT.read_bytes())
    pin(
        Path(data.__file__),
        prep["bindings"][str(Path(data.__file__).relative_to(ROOT))],
    )
    pin(data.PROTOCOL, prep["bindings"][str(data.PROTOCOL.relative_to(ROOT))])
    pin(data.previous.RECEIPT, DATA_SHA)
    previous = json.loads(data.previous.RECEIPT.read_bytes())
    pin(Path(data.previous.__file__), previous["api_sha256"])
    pin("scripts/etym/tla_translation_data.py", previous["native_codec_sha256"])
    for name in ("fit.jsonl.gz", "fit.ink.gz", "fit.dictionary.json.gz"):
        pin(data.previous.PUBLIC / name, previous["files"][name])
    base = ROOT / "models/tla_contextual_reader"
    pin(
        base / "fit.json",
        "7e435e4be1ff6fb000996fbe4e3bcdd15ff540f5ed1e95d86afc6d71127bc1fb",
    )
    base_fit = json.loads((base / "fit.json").read_bytes())
    pin(base / "reader.json.gz", base_fit["files"]["reader.json.gz"])
    pin(
        "ilm/tla_contextual_reader.py",
        base_fit["bindings"]["ilm/tla_contextual_reader.py"],
    )
    for path in (
        Path(__file__),
        Path(model.__file__),
        ROOT / "scripts/read_tla_open_spelling.py",
        ROOT / "scripts/qualify_tla_open_spelling.py",
        ROOT / "scripts/train_tla_contextual_reader.py",
    ):
        pin(path)
    return pins


def benchmark(stage, scratch, probes, novel, expected_known):
    start = monotonic()
    reader = model.OpenReader.load(stage)
    restore = monotonic() - start
    bench = {}
    for mode in model.MODES:
        start = monotonic()
        original = [reader.predict(png, mode) for _, png in probes]
        elapsed = monotonic() - start
        for result, expected in zip(original, expected_known, strict=True):
            if result["words"] != expected["words"]:
                raise ValueError("Changed a known FIT prediction")
        start = monotonic()
        opened = reader.predict(novel, mode)
        open_seconds = monotonic() - start
        bench[mode] = dict(
            warm_fit_seconds=elapsed,
            native_fit_count=len(probes),
            fixture_open_seconds=open_seconds,
            fixture_sha256=sha256(encoded(opened)).hexdigest(),
        )
        native_path = scratch / "source.png"
        native_path.write_bytes(novel)
        output = scratch / "read.json"
        cli_start = monotonic()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.read_tla_open_spelling",
                "--model",
                str(stage),
                "--source",
                str(native_path),
                "--output",
                str(output),
                "--mode",
                mode,
            ],
            check=True,
            cwd=ROOT,
        )
        bench[mode]["fresh_cli_seconds"] = monotonic() - cli_start
        if json.loads(output.read_bytes()) != opened:
            raise ValueError("Restored public CLI disagrees")
    start = monotonic()
    all_modes = reader.predict_all(novel)
    together = monotonic() - start
    for mode, result in all_modes.items():
        if sha256(encoded(result)).hexdigest() != bench[mode]["fixture_sha256"]:
            raise ValueError("Shared and single-mode inference disagree")
    return dict(load_seconds=restore, fixture_predict_all_seconds=together, modes=bench)


def train(source_sha, reservation_sha):
    from scripts.etym import tla_open_form_data as data

    group = resources()
    start = monotonic()
    pins = authenticate(data, source_sha, reservation_sha)
    base = Reader.load(ROOT / "models/tla_contextual_reader")
    probes = []
    line_ids = set()
    components = set()

    def lines():
        for line in data.train():
            if line.id in line_ids:
                raise ValueError("Repeated FIT line")
            line_ids.add(line.id)
            components.add(line.component)
            if len(probes) < 16:
                probes.append((line.id, line.png))
            yield line

    state = model.build(lines(), base)
    if (
        len(line_ids),
        len(components),
        len(state["addresses"]),
        len(state["analyses"]),
    ) != (12549, 63, 64522, 12896):
        raise ValueError("Terminal FIT exposure disagrees")
    fit_wall = monotonic() - start
    # Out-of-inventory CPU exercise created from the first FIT word only.
    word = model.decode(probes[0][1])[0][3]
    novel = word + word
    while model.form_key(novel) in base.state["forms"]:
        novel += word
    fixture = data.native.pack((novel,), data.train_palette())
    expected_known = [base.predict(png, "context") for _, png in probes]
    info = dict(
        bindings=pins,
        rows=len(line_ids),
        components=len(components),
        occurrences=len(state["addresses"]),
        modes=list(model.MODES),
        maximum_analyses=model.MAX_LABELS,
        analyses=len(state["analyses"]),
        forms=len(state["spellings"]),
        views=len(state["postings"]),
        printed_top=model.TOP,
        probe_ids=[i for i, _ in probes],
        fixture_source_sha256=sha256(fixture).hexdigest(),
        packages={k: version(k) for k in ("rapidfuzz", "Pillow", "numpy")},
        fit_wall_seconds=fit_wall,
    )
    del base
    with TemporaryDirectory(prefix=".tla-open-spelling-", dir=DEST.parent) as temp:
        scratch = Path(temp)
        stage = scratch / "model"
        stage.mkdir()
        path = stage / "counts.json.gz"
        with path.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5
        ) as gz:
            gz.write(encoded(state))
        del state
        gc.collect()
        info["files"] = {path.name: file_sha(path)}
        info["additional_model_bytes"] = path.stat().st_size
        (stage / "fit.json").write_bytes(encoded(info))
        info["benchmark"] = benchmark(stage, scratch, probes, fixture, expected_known)
        info["elapsed_seconds"] = monotonic() - start
        info["affinity"] = sorted(os.sched_getaffinity(0))
        info["cgroup"] = {
            k: (group / k).read_text().strip()
            for k in (
                "cpu.max",
                "cpu.stat",
                "memory.max",
                "memory.peak",
                "memory.swap.max",
                "memory.swap.peak",
            )
        }
        (stage / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
        if DEST.exists():
            raise FileExistsError(DEST)
        stage.rename(DEST)
    print("terminal", file_sha(DEST / "fit.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--reservation-sha256", required=True)
    args = p.parse_args()
    work = ROOT / "artifacts/tla_open_spelling"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if DEST.exists():
            raise FileExistsError(DEST)
        train(args.source_sha256, args.reservation_sha256)
