"""Reproduce the first enrolled count-writer reply per split with each public CLI mode."""

import argparse
import gzip
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence"
NATIVE = PUBLIC / "definition_count_writer"
MODEL = ROOT / "models/definition_count_writer"
SOURCES = PUBLIC / "definition_count_data"
RESERVATION = PUBLIC / "definition_count_assessment/reservation.json"
FREEZE_SHA = "7bdd4afd0c5eab766ed27f679e669ed440912a966348326329e37e88bd82d2dd"
FIT_SHA = "e60b0ef915067f88914d6967d842f886116324cb5d815074616cede5e553650d"
MODES = ("ordered", "bag", "plain")

# This worker runs once in the checkout for discovery, then again in each
# isolated deployment. Keep its own imports apart from the product's paths.
WORKER = """
import json, os, pathlib, sys, time
root = pathlib.Path.cwd().resolve()
mode = sys.argv[1]
seen = set()
def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = pathlib.Path(os.fsdecode(args[0]))
        if not path.is_absolute():
            path = root / path
        if path.is_relative_to(root):
            rel = str(path.relative_to(root))
            if rel.startswith(("models/","artifacts/","references/","data/","datasets/")):
                seen.add(rel)
sys.addaudithook(audit)
from scripts import write_count_definition as cli
from ilm import derivative_ink as ink
start = time.perf_counter()
model = cli.language.Model.load(cli.FIT, mode)
load_s = time.perf_counter()-start
cases = []
for name in sys.argv[2:]:
    raw = pathlib.Path(name).read_bytes()
    expected = model.predict(raw)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        result = model.predict(raw)
        times.append(time.perf_counter()-start)
        if result != expected:
            raise ValueError("Warm predictions differ")
    png = expected.pop("png")
    cases.append(dict(answer=expected, png=cli.digest(png), warm_s=times))
project = set()
external = set()
third_party = set()
unexpected = []
for name, mod in tuple(sys.modules.items()):
    path = getattr(mod, "__file__", None)
    if not path:
        continue
    path = pathlib.Path(path).resolve()
    if path.is_relative_to(root):
        project.add(str(path.relative_to(root)))
    elif name.split(".")[0] in {"ilm","scripts"}:
        unexpected.append(name)
    elif "site-packages" in path.parts and path.is_file():
        external.add(str(path))
        third_party.add(name.split(".")[0])
maps = set()
for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
    parts = line.split(maxsplit=5)
    if len(parts) == 6 and parts[5].startswith("/"):
        p = pathlib.Path(parts[5])
        if p.is_file():
            maps.add(str(p.resolve()))
import numpy, PIL
print(json.dumps(dict(project=sorted(project), opened=sorted(seen), external=sorted(external),
    imported=sorted(third_party), maps=sorted(maps), unexpected=unexpected,
    torch_loaded="torch" in sys.modules, cases=cases, load_s=load_s,
    numpy=numpy.__version__,pillow=PIL.__version__,font=ink.FONTS["primary"])))
"""


def manifest(path, pin):
    obj = data.read(path, pin)
    for root, members in ((path.parent, obj["files"]), (ROOT, obj["bindings"])):
        for name, checksum in members.items():
            target = (root / name).resolve()
            data.check(
                target.is_relative_to(root) and data.sha(target) == checksum,
                "Changed bound file " + name,
            )
    return obj


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def select(out):
    panel = json.loads((SOURCES / "panel.json").read_bytes())
    reservation = json.loads(RESERVATION.read_bytes())
    cases = {}
    for split in ("dev", "test"):
        first = reservation["cases"][split][0]
        with gzip.open(NATIVE / (split + ".emissions.jsonl.gz"), "rb") as f:
            row = json.loads(next(f))
        data.check(
            all(
                row[k] == first[k] == panel[split][0][k]
                for k in ("id", "group", "source", "ordinal")
            ),
            "First panel address differs",
        )
        with gzip.open(SOURCES / (split + ".sources.jsonl.gz"), "rb") as f:
            from itertools import islice

            src = json.loads(next(islice(f, row["ordinal"], None)))
        data.check(
            all(src[k] == row[k] for k in ("id", "group", "source")),
            "Source ordinal differs",
        )
        directory = out / split
        directory.mkdir()
        with ZipFile(NATIVE / (split + ".pixels.zip")) as archive:
            png = archive.read(row["source"] + ".png")
            fields = {k: src[k] for k in ink.FIELDS}
            data.check(
                data.digest(png) == row["source"]
                and ink.read_source(png) == fields
                and ink.source(**fields) == png,
                "Original source PNG or four optical fields differ",
            )
            (directory / "source.png").write_bytes(png)
            expected = {}
            for mode in MODES:
                arm = row["arms"][mode]
                blob = archive.read(arm["png"] + ".png")
                words = ink.read_answer(blob).split()
                data.check(
                    data.digest(blob) == arm["png"]
                    and ink.answer(arm["text"]) == blob
                    and words == arm["text"].split()
                    and len(words) == arm["length"],
                    "Archived native words differ",
                )
                stop = arm["stop"]
                data.check(
                    (stop == "empty" and not words)
                    or (stop == "eos" and 0 < len(words) < 48)
                    or (stop == "cap" and len(words) == 48),
                    "Unrecognized word/stop event",
                )
                expected[mode] = dict(
                    raw=blob, **{k: arm[k] for k in ("text", "length", "stop", "png")}
                )
        cases[split] = dict(
            id=row["id"],
            group=row["group"],
            ordinal=row["ordinal"],
            source=row["source"],
            head=fields["head"],
            expected=expected,
        )
    return cases


def run(cmd, cwd, env):
    start = perf_counter()
    call = subprocess.run(
        cmd, cwd=cwd, env=env, check=True, stdout=subprocess.PIPE, text=True
    )
    return json.loads(call.stdout), perf_counter() - start


def fingerprint(paths, root):
    return {
        str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=data.sha(p))
        for p in sorted(paths)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PUBLIC / "definition_count_cli")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error(
            "Choose a new output directory to preserve the original measurements"
        )
    affinity = sorted(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    memory = (cg / "memory.max").read_text().strip()
    swap = (cg / "memory.swap.max").read_text().strip()
    data.check(
        len(affinity) == 1
        and memory.isdigit()
        and int(memory) <= 2 * 1024**3
        and swap == "0",
        "Use one CPU, at most 2 GiB and zero swap",
    )
    start = perf_counter()
    seal = manifest(NATIVE / "freeze.json", FREEZE_SHA)
    fit = manifest(MODEL / "fit.json", FIT_SHA)
    data.check(
        seal["bindings"][str((MODEL / "fit.json").relative_to(ROOT))] == FIT_SHA,
        "Unbound FIT state",
    )
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    env.pop("PYTHONPATH", None)
    # Stage the result atomically. No fit or private reference directory is
    # present in the inference bundle. Project files are hard links.
    with TemporaryDirectory(dir=out.parent) as tmp, TemporaryDirectory(
        dir=ROOT / "artifacts"
    ) as sandbox:
        release = Path(tmp) / "release"
        release.mkdir()
        cases = select(release)
        inputs = [str(release / k / "source.png") for k in cases]
        discovered, _ = run(
            [sys.executable, "-B", "-c", WORKER, "ordered", inputs[0]], ROOT, env
        )
        code_paths = [ROOT / p for p in discovered["project"]]
        code = fingerprint(code_paths, ROOT)
        timings = {}
        deploy = {}
        system = None
        for mode in MODES:
            stage = Path(sandbox) / mode
            paths = [MODEL / "fit.json", MODEL / (mode + ".json.gz")]
            relative = [str(p.relative_to(ROOT)) for p in paths]
            for p in [*code_paths, *paths]:
                dest = stage / p.relative_to(ROOT)
                dest.parent.mkdir(exist_ok=True, parents=True)
                os.link(p, dest)
            warm, _ = run(
                [sys.executable, "-B", "-c", WORKER, mode, *inputs], stage, env
            )
            # In discovery the input sample is under the checkout's staging
            # directory. Only the restricted bundle is used for measurements.
            data.check(
                warm["project"] == discovered["project"]
                and not warm["unexpected"]
                and warm["opened"] == sorted(relative),
                "Import or read outside the deployed mode",
            )
            assets = fingerprint(paths, ROOT)
            deploy[mode] = dict(
                assets=assets,
                project_bytes=sum(d["bytes"] for d in (code | assets).values()),
            )
            timings[mode] = dict(warm_load_s=warm["load_s"], splits={})
            ext_paths = {Path(p) for p in warm["external"]}
            mapped = {Path(p) for p in warm["maps"]}
            font = Path(warm["font"])
            # All observed third-party Python modules plus file-backed maps.
            # Keep disk sizes distinct from resident process memory.
            extras = {
                str(p): p.stat().st_size for p in sorted(mapped | ext_paths | {font})
            }
            snapshot = dict(
                python=platform.python_version(),
                numpy=warm["numpy"],
                pillow=warm["pillow"],
                third_party_names=warm["imported"],
                torch_loaded=warm["torch_loaded"],
                python_prefix=sys.prefix,
                font=dict(
                    path=str(font), bytes=font.stat().st_size, sha256=data.sha(font)
                ),
                observed_files=extras,
                observed_bytes=sum(extras.values()),
                imported_site_files=len(ext_paths),
                mapped_files=len(mapped),
            )
            if system is None:
                system = snapshot
            else:
                data.check(
                    snapshot == system,
                    "External runtime differed between the isolated modes",
                )
            for i, (split, c) in enumerate(cases.items()):
                expected = c["expected"][mode]
                replay = warm["cases"][i]
                payload = {k: expected[k] for k in ("text", "stop", "length")}
                data.check(
                    replay["answer"] == payload and replay["png"] == expected["png"],
                    "Warm output differs",
                )
                dest = release / split / mode
                rss = Path(sandbox) / "rss"
                cmd = [
                    "/usr/bin/time",
                    "-f",
                    "%M",
                    "-o",
                    str(rss),
                    sys.executable,
                    "-m",
                    "scripts.write_count_definition",
                    "--mode",
                    mode,
                    inputs[i],
                    "--out-dir",
                    str(dest),
                ]
                trace, wall = run(cmd, stage, env)
                data.check(
                    trace == json.loads((dest / "answer.json").read_bytes())
                    and trace
                    == dict(
                        **payload,
                        mode=mode,
                        input_sha256=c["source"],
                        answer_sha256=expected["png"],
                        load_seconds=trace["load_seconds"],
                        predict_seconds=trace["predict_seconds"],
                    ),
                    "Public CLI output record differs",
                )
                data.check(
                    (dest / "answer.png").read_bytes() == expected["raw"],
                    "Public answer PNG differs",
                )
                timings[mode]["splits"][split] = dict(
                    fresh_process_s=wall,
                    load_s=trace["load_seconds"],
                    predict_s=trace["predict_seconds"],
                    rss_kib=int(rss.read_text()),
                    warm_s=replay["warm_s"],
                )
        for c in cases.values():
            c["arms"] = c.pop("expected")
            for arm in c["arms"].values():
                arm.pop("raw")
        licence = data.PUBLIC / "WORDNET-LICENSE.txt"
        shutil.copyfile(licence, release / licence.name)
        samples = fingerprint([p for p in release.rglob("*") if p.is_file()], release)
        report = dict(
            fit_sha256=FIT_SHA,
            freeze_sha256=FREEZE_SHA,
            reproducer_sha256=data.sha(Path(__file__)),
            fit_files=len(fit["files"]),
            fit_bindings=len(fit["bindings"]),
            release_files=len(seal["files"]),
            release_bindings=len(seal["bindings"]),
            cases=cases,
            sample_files=samples,
            code=code,
            per_mode=deploy,
            system=system,
            timings=timings,
            affinity=affinity,
            memory_max=int(memory),
            swap_max=int(swap),
            elapsed_s=perf_counter() - start,
        )
        write_json(release / "replay.json", report)
        release.rename(out)
    print(data.sha(out / "replay.json"))


if __name__ == "__main__":
    main()
