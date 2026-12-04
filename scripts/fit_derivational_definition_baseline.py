"""Fit and audit the two registered CPU definition writers on native FIT pages."""

import argparse
from collections import Counter
import fcntl
import gzip
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import PIL
import scipy

from ilm import derivative_ink as codec
from ilm import derivational_definition_baseline as writer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = writer.DEFAULT
WORK = ROOT / "artifacts/derivational_definition_baseline"
PUBLIC = ROOT / "references/evidence/derivational_definition_baseline"
PROTOCOL = ROOT / "references/derivational_definition_baseline_protocol.md"
RESERVE = ROOT / "references/evidence/visual_derivative_assessment/reservation.json"
SOURCE = ROOT / "references/evidence/affix_definition_data/preparation.json"


def json_bytes(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def resources():
    base = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("0::")[
        -1
    ].strip().lstrip("/")
    cpu, period = (base / "cpu.max").read_text().split()
    memory = (base / "memory.max").read_text().strip()
    if (
        len(os.sched_getaffinity(0)) != 1
        or cpu == "max"
        or int(cpu) > int(period)
        or memory == "max"
        or int(memory) > 4 * 2**30
        or (base / "memory.swap.max").read_text().strip() != "0"
    ):
        raise ValueError("Expected at most one CPU, 4 GiB and zero swap")
    return base


def pinned(path, expected=None):
    digest = writer.sha(path.read_bytes())
    if expected and digest != expected:
        raise ValueError(f"Changed file {path}")
    return digest


def packed(src):
    return codec.source(*(src[k] for k in codec.FIELDS))


def fit(source_sha, panel_sha):
    from scripts.etym import affix_definition_data as data

    cgroup = resources()
    t0, cpu0 = perf_counter(), process_time()
    bindings = {
        str(p.relative_to(ROOT)): pinned(p, pin)
        for p, pin in [
            (SOURCE, source_sha),
            (RESERVE, panel_sha),
            (
                ROOT / "references/evidence/visual_derivative_qwen/requests.json",
                "ef4362b4c6e9c9cac3c4594199bc06d5dc32bba4df986f160dd3c26f5c3ace57",
            ),
            (
                PROTOCOL,
                "012ce388edaa2fc8e64b939f86071264054125c730d6f150f0f44e686c372d2f",
            ),
            (Path(data.__file__), None),
            (Path(codec.__file__), None),
            (Path(writer.__file__), None),
            (Path(__file__).resolve(), None),
            (ROOT / "scripts/write_derivational_definition.py", None),
            (ROOT / "tests/test_derivational_definition_baseline.py", None),
        ]
    }
    prep, panel = (json.loads(p.read_bytes()) for p in (SOURCE, RESERVE))
    if panel["preparation_sha256"] != source_sha or panel[
        "source_codec_sha256"
    ] != pinned(Path(codec.__file__)):
        raise ValueError("Panel and data/codec disagree")
    fit_path = SOURCE.parent / "fit.jsonl.gz"
    bindings[str(fit_path.relative_to(ROOT))] = pinned(
        fit_path, prep["files"][fit_path.name]
    )
    if (
        panel["bindings"][str(fit_path.relative_to(ROOT))]
        != bindings[str(fit_path.relative_to(ROOT))]
    ):
        raise ValueError("Panel and FIT archive disagree")
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK / "fit.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    rows = []
    ledger = []
    n_alternatives = 0
    for raw in data.train():
        image = packed(raw)
        src = codec.read_source(image)
        if src != {k: raw[k] for k in codec.FIELDS}:
            raise ValueError(f"FIT source readback failed: {raw['id']}")
        targets = []
        hashes = []
        for definition in raw["definitions"]:
            ink = codec.answer(definition)
            value = codec.read_answer(ink)
            if value != definition or not value:
                raise ValueError(f"FIT target readback failed: {raw['id']}")
            targets.append(value)
            hashes.append(writer.sha(ink))
        n_alternatives += len(targets)
        programs = [writer.induce(src, t) for t in targets]
        rows.append(
            dict(
                id=raw["id"],
                group=raw["group"],
                **src,
                targets=targets,
                programs=programs,
            )
        )
        ledger.append([raw["id"], writer.sha(image), hashes])
    if len(rows) != panel["fit_cases"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("FIT count or membership differs")
    t_read = perf_counter()
    rt = writer.Baseline(rows)
    validation = rt.select()
    t_selected = perf_counter()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    assets = {}
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        model = Path(tmp) / "checkpoint"
        model.mkdir()
        state = gzip.compress(
            json_bytes(dict(rows=rows, selection=rt.selection)),
            compresslevel=6,
            mtime=0,
        )
        (model / "model.json.gz").write_bytes(state)
        write(model / "fit.json", {"files": {"model.json.gz": writer.sha(state)}})
        fit_inputs = gzip.compress(
            b"".join(json_bytes(x) + b"\n" for x in ledger), mtime=0
        )
        assets["fit.images.jsonl.gz"] = fit_inputs
        assets["validation.json.gz"] = gzip.compress(json_bytes(validation), mtime=0)
        probe = packed(rows[0])
        (Path(tmp) / "source.png").write_bytes(probe)
        replay, timing = {}, {}
        for mode in ("nearest", "transfer"):
            started = perf_counter()
            cli = [
                sys.executable,
                "-m",
                "scripts.write_derivational_definition",
                str(Path(tmp) / "source.png"),
                "--mode",
                mode,
                "--model",
                str(model),
                "--output",
                str(Path(tmp) / "out.png"),
                "--trace",
                str(Path(tmp) / "trace.json"),
            ]
            subprocess.run(cli, cwd=ROOT, check=True)
            cold = perf_counter() - started
            original = rt.predict(probe, mode)
            if (Path(tmp) / "out.png").read_bytes() != original.pop("png"):
                raise ValueError("Fresh CLI pixels differ")
            if json.loads((Path(tmp) / "trace.json").read_bytes()) != original:
                raise ValueError("Fresh CLI trace differs")
            replay[mode] = original
            elapsed = []
            for sample in rows[: min(32, len(rows))]:
                page = packed(sample)
                tick = perf_counter()
                rt.predict(page, mode)
                elapsed.append(perf_counter() - tick)
            timing[mode] = dict(
                cold_cli_wall_s=cold,
                warm_n=len(elapsed),
                warm_median_s=statistics.median(elapsed),
                warm_sum_s=sum(elapsed),
            )
        assets["replay.json"] = json_bytes(
            dict(id=rows[0]["id"], source=writer.sha(probe), modes=replay)
        )
        for name, raw in assets.items():
            (PUBLIC / name).write_bytes(raw)
        usage = {
            k: (cgroup / k).read_text().strip()
            for k in (
                "cpu.max",
                "memory.max",
                "memory.peak",
                "memory.swap.max",
                "memory.swap.peak",
                "cpu.stat",
            )
        }
        license_path = SOURCE.parent / "WORDNET-LICENSE.txt"
        license_bytes = license_path.read_bytes()
        if writer.sha(license_bytes) != prep["files"][license_path.name]:
            raise ValueError("Changed WordNet licence")
        (model / license_path.name).write_bytes(license_bytes)
        files = {
            "model.json.gz": writer.sha(state),
            license_path.name: writer.sha(license_bytes),
        }
        receipt = dict(
            bindings=bindings,
            files=files,
            evidence={name: writer.sha(b) for name, b in assets.items()},
            fit_rows=len(rows),
            fit_families=len(set(rt.groups)),
            fit_affixes=len(rt.by_affix),
            attested_targets=n_alternatives,
            actual_target_surfaces=len(rt.targets),
            programs=len(rt.programs),
            dynamic_rows=sum(
                any(a[0] != "literal" for p in r["programs"] for a in p) for r in rows
            ),
            atom_fields=Counter(
                atom[0] for r in rows for program in r["programs"] for atom in program
            ),
            validation_queries=len(validation["rows"]),
            validation=rt.selection,
            global_validation_scores=validation["global_scores"],
            policies=writer.POLICIES,
            wall_s=perf_counter() - t0,
            cpu_s=process_time() - cpu0,
            source_qa_and_induction_s=t_read - t0,
            indexing_validation_s=t_selected - t_read,
            latency=timing,
            cgroup=usage,
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            packages=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                pillow=PIL.__version__,
            ),
            fonts={p: pinned(Path(p)) for p in codec.FONTS.values()},
            model_bytes=len(state),
        )
        write(model / "fit.json", receipt)
        model.rename(OUTPUT)
    print("fit", pinned(OUTPUT / "fit.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-sha", required=True)
    p.add_argument("--panel-sha", required=True)
    args = p.parse_args()
    fit(args.source_sha, args.panel_sha)
