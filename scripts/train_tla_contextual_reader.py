"""Fit one contextual word reader on the authenticated inner-FIT projection."""

import argparse
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, process_time

from ilm import tla_contextual_reader as model

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models/tla_contextual_reader"
WORK = ROOT / "artifacts/tla_contextual_reader"
RESERVATION = ROOT / "references/evidence/tla_word_reading_assessment/reservation.json"
DATA_SHA = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"
ROSTER_SHA = "87682d5921f91e1caa76048b6218aa8b86c1ed4c528640a39090bf0ce1627f95"


def resources():
    relative = Path("/proc/self/cgroup").read_text().strip().split("0::")[-1]
    path = Path("/sys/fs/cgroup") / relative.lstrip("/")
    quota, period = (path / "cpu.max").read_text().split()
    memory = (path / "memory.max").read_text().strip()
    if (
        len(os.sched_getaffinity(0)) != 1
        or quota == "max"
        or int(quota) > int(period)
        or memory == "max"
        or int(memory) > 4 * 2**30
        or (path / "memory.swap.max").read_text().strip() != "0"
    ):
        raise ValueError("Requires one CPU, <=4 GiB cgroup and zero swap")
    return path


def checked_lines(lines, roster, probes):
    """Verify row identity before a row can contribute counts."""
    for i, (line, expected) in enumerate(zip(lines, roster, strict=True)):
        if (line.id, line.component) != (expected["id"], expected["component"]):
            raise ValueError("Inner-FIT membership or order disagrees with reservation")
        if i < 32:
            probes.append((line.id, line.png))
        yield line


def production(source_sha, roster_sha):
    from scripts.etym import tla_word_reading_data as data

    if (source_sha, roster_sha) != (DATA_SHA, ROSTER_SHA):
        raise ValueError("Wrong externally sealed data or roster")
    group = resources()
    start, cpu = monotonic(), process_time()
    bindings = {}

    def pin(path, expected=None):
        digest = model.file_sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Binding changed: {path}")
        bindings[str(path.relative_to(ROOT))] = digest

    pin(
        ROOT / "references/tla_contextual_reading_protocol.md",
        "9ff3d43dc2115dd84235e4d0241dc3b6744838c4498141ade0d47c86d2e631ce",
    )
    pin(RESERVATION, roster_sha)
    pin(data.RECEIPT, source_sha)
    source = json.loads(data.RECEIPT.read_bytes())
    reserve = json.loads(RESERVATION.read_bytes())
    if source["reservation_sha256"] != roster_sha:
        raise ValueError("Data projection bound to different split")
    pin(
        ROOT / "references/tla_word_reading_assessment_protocol.md",
        reserve["protocol_sha256"],
    )
    roster_path = RESERVATION.parent / "fit.ids.jsonl.gz"
    pin(roster_path, reserve["files"][roster_path.name])
    pin(Path(data.__file__), source["api_sha256"])
    pin(data.PROTOCOL, source["protocol_sha256"])
    pin(ROOT / "scripts/etym/tla_translation_data.py", source["native_codec_sha256"])
    for name in ("fit.jsonl.gz", "fit.dictionary.json.gz", "fit.ink.gz"):
        pin(data.PUBLIC / name, source["files"][name])
    for path in (
        Path(__file__),
        Path(model.__file__),
        ROOT / "scripts/read_tla_words.py",
        ROOT / "ilm/visual_lm/tla_contextual_reader.py",
    ):
        pin(path)
    probes = []
    with gzip.open(roster_path, "rt") as stream:
        reader = model.fit(
            checked_lines(data.train(), map(json.loads, stream), probes),
            data.dictionary(),
        )
    st = reader.state
    if (st["rows"], st["components"], st["total"], len(st["lemma_counts"])) != (
        source["fit_lines"],
        source["fit_components"],
        source["fit_words"],
        source["fit_lemma_ids"],
    ):
        raise ValueError("Terminal census disagrees with split-isolated data")
    if len(st["dictionary"]) != len(st["lemma_counts"]):
        raise ValueError("Unaccounted FIT lemma in dictionary")
    build_seconds = monotonic() - start
    with TemporaryDirectory(prefix=".tla-reader-", dir=DEST.parent) as temporary:
        stage = Path(temporary) / "model"
        path = reader.save(stage)
        arm_stats = {}
        del reader, st
        t0 = monotonic()
        restored = model.Reader.load(stage)
        load_time = monotonic() - t0
        for mode in model.MODES:
            t0 = monotonic()
            outputs = [restored.predict(png, mode) for _, png in probes]
            secs = monotonic() - t0
            arm_stats[mode] = dict(
                seconds=secs,
                words=sum(len(r["words"]) for r in outputs),
                candidate_evaluations=sum(
                    len(w["candidates"]) for r in outputs for w in r["words"]
                ),
                predictions_sha256=sha256(model.encoded(outputs)).hexdigest(),
            )
            source_path = Path(temporary) / "first.png"
            source_path.write_bytes(probes[0][1])
            output_path = Path(temporary) / (mode + ".json")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.read_tla_words",
                    "--model",
                    str(stage),
                    "--source",
                    str(source_path),
                    "--output",
                    str(output_path),
                    "--mode",
                    mode,
                ],
                cwd=ROOT,
                check=True,
            )
            if json.loads(output_path.read_bytes()) != outputs[0]:
                raise ValueError("Fresh process disagrees with restored model")
        st = restored.state
        info = dict(
            files={path.name: model.file_sha(path)},
            bindings=bindings,
            model_bytes=path.stat().st_size,
            rows=st["rows"],
            components=st["components"],
            words=st["total"],
            lemma_ids=len(st["lemma_counts"]),
            forms=len(st["forms"]),
            analyses=len(st["analyses"]),
            features=len(st["features"]),
            format=st["format"],
            fit_passes=1,
            probe_ids=[i for i, _ in probes],
            benchmark=arm_stats,
            build_wall_seconds=build_seconds,
            cold_model_load_seconds=load_time,
            process_cpu_seconds=process_time() - cpu,
            elapsed_seconds=monotonic() - start,
            cgroup={
                k: (group / k).read_text().strip()
                for k in (
                    "memory.max",
                    "memory.peak",
                    "memory.swap.peak",
                    "memory.swap.max",
                    "cpu.max",
                    "cpu.stat",
                )
            },
            affinity=sorted(os.sched_getaffinity(0)),
        )
        (stage / "fit.json").write_text(
            json.dumps(info, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if DEST.exists():
            raise FileExistsError(DEST)
        stage.rename(DEST)
    print("terminal", model.file_sha(DEST / "fit.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--reservation-sha256", required=True)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if DEST.exists():
            raise FileExistsError(DEST)
        production(args.source_sha256, args.reservation_sha256)


if __name__ == "__main__":
    main()
