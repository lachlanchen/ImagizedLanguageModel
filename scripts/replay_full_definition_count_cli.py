"""Replay the full count writer from original four-row pages and standalone heads."""

import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data
from scripts.etym import unlisted_head_data as unlisted
from scripts.replay_definition_count_cli import fingerprint, manifest, run, write_json

ROOT = data.ROOT
PUB = ROOT / "references/evidence"
RELEASE = PUB / "full_definition_count"
FREEZE_SHA = "d140647ed91263480d9c8e7fe78a308a1245cf19fd2d1f2ab7183888987ee442"
PAGES = PUB / "unlisted_head_pages"
FOUR_RESERVATION = PUB / "visual_derivative_assessment/reservation.json"
TASKS = ("four_field", "unlisted")

WORKER = """
import json, os, sys, time
from pathlib import Path
root=Path.cwd().resolve()
opened=set()
def audit(event,args):
    if event=="open" and isinstance(args[0], (str,bytes)):
        p=Path(os.fsdecode(args[0]))
        if not p.is_absolute(): p=root/p
        if p.is_relative_to(root):
            rel=str(p.relative_to(root))
            if rel.startswith(("data/","models/","references/","datasets/")) and rel not in input_names:
                opened.add(rel)
input_names={str(Path(name).relative_to(root)) for name in sys.argv[2:] if Path(name).is_relative_to(root)}
sys.addaudithook(audit)
from scripts import define_counted_word as cli
from ilm import derivative_ink as ink
start=time.perf_counter()
reader=cli.JointReader.load() if sys.argv[1]=="unlisted" else None
head_restore=time.perf_counter()-start if reader else None
start=time.perf_counter()
model=cli.language.Model.load(cli.FULL,"ordered")
count_restore=time.perf_counter()-start
results=[]
for name in sys.argv[2:]:
    raw=Path(name).read_bytes()
    records=[]
    timings=[]
    for _ in range(4):
        start=time.perf_counter()
        page,answer,detail=cli.emit(model,raw,reader)
        elapsed=time.perf_counter()-start
        png=answer.pop("png")
        records.append(dict(**answer,input_sha256=cli.digest(raw),page_sha256=cli.digest(page) if page else None,answer_sha256=cli.digest(png)))
        timings.append(dict(wall=elapsed,**detail))
    if any(r!=records[0] for r in records): raise ValueError("Restored predictions differ")
    results.append(dict(result=records[0],initial=timings[0],warm=timings[1:]))
project=set()
escaped=[]
external=set()
names=set()
for name,mod in list(sys.modules.items()):
    f=getattr(mod,"__file__",None)
    if not f: continue
    p=Path(f).resolve()
    if p.is_relative_to(root):
        project.add(str(p.relative_to(root)))
    elif name.split(".")[0] in ("scripts","ilm"):
        escaped.append(name)
    elif "site-packages" in p.parts and p.is_file():
        external.add(str(p))
        names.add(name.split(".")[0])
maps=set()
for line in Path("/proc/self/maps").read_text().splitlines():
    parts=line.split(maxsplit=5)
    if len(parts)==6 and parts[5].startswith("/") and Path(parts[5]).is_file():
        maps.add(str(Path(parts[5]).resolve()))
font=Path(ink.FONTS["primary"])
import numpy,PIL
print(json.dumps(dict(project=sorted(project),escaped=escaped,assets=sorted(opened),results=results,
                      packages=sorted(names),modules=len(external),maps=len(maps),torch="torch" in sys.modules,
                      external={p:Path(p).stat().st_size for p in sorted(external|maps|{str(font)})},
                      font=dict(path=str(font),sha256=cli.digest(font.read_bytes()),bytes=font.stat().st_size),
                      numpy=numpy.__version__,pillow=PIL.__version__,count_restore=count_restore,head_restore=head_restore)))
"""


def read_rows(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def sources(out, pins):
    panel = data.read(FOUR_RESERVATION, pins[str(FOUR_RESERVATION.relative_to(ROOT))])[
        "cases"
    ]
    page_rows = {r["id"]: r for r in read_rows(PAGES / "pages.jsonl.gz")}
    cases = {}
    for task in TASKS:
        rows = read_rows(RELEASE / (task + ".emissions.jsonl.gz"))
        choices = [(s, next(r for r in rows if r["split"] == s)) for s in data.SPLITS]
        if task == "unlisted":
            choices.append(
                ("first_missing", next(r for r in rows if r["input_page"] is None))
            )
        with ZipFile(RELEASE / (task + ".pixels.zip")) as pixels, ZipFile(
            PAGES / "pixels.zip"
        ) as page_bank:
            for name, row in choices:
                split = row["split"]
                directory = out / task / name
                directory.mkdir(parents=True)
                if task == "four_field":
                    recipient = panel[split][0]
                    src = next(
                        r for r in data.inputs(split) if r["id"] == recipient["id"]
                    )
                    original = ink.source(**{k: src[k] for k in ink.FIELDS})
                    original_page = original
                    head = src["head"]
                else:
                    recipient = next(
                        r for r in unlisted.inputs(split) if r["id"] == row["id"]
                    )
                    if name != "first_missing":
                        data.check(
                            recipient["ordinal"] == 0, "Not the first enrolled head"
                        )
                    original = recipient["png"]
                    proj = page_rows[row["id"]]
                    data.check(
                        proj["id"] == recipient["id"]
                        and proj["head_png"] == row["source"]
                        and proj["page_png"] == row["input_page"],
                        "Different source-only head/page projection",
                    )
                    original_page = (
                        page_bank.read(proj["page_png"] + ".png")
                        if proj["page_png"]
                        else None
                    )
                    head = ink.read_answer(original)
                data.check(
                    all(
                        row[k] == recipient[k]
                        for k in ("id", "ordinal", "group", "source")
                    ),
                    "Panel order or source differs",
                )
                data.check(
                    original == pixels.read(row["source"] + ".png")
                    and data.digest(original) == row["source"],
                    "Different original image",
                )
                if original_page is not None:
                    data.check(
                        original_page == pixels.read(row["input_page"] + ".png")
                        and data.digest(original_page) == row["input_page"]
                        and ink.read_source(original_page)["head"] == head,
                        "Native four-row page differs",
                    )
                ans = row["arms"]["count"]
                raw_answer = pixels.read(ans["png"] + ".png")
                text = ink.read_answer(raw_answer)
                data.check(
                    raw_answer == ink.answer(text)
                    and text == ans["text"]
                    and len(text.split()) == ans["length"]
                    and data.digest(raw_answer) == ans["png"],
                    "Native answer differs",
                )
                if original_page is None:
                    data.check(
                        ans["stop"] == "abstain"
                        and ans["length"] == 0
                        and ans["status"] != "returned",
                        "Dropped missing page",
                    )
                else:
                    data.check(
                        ans["status"] == "returned"
                        and ans["stop"]
                        == (
                            "cap"
                            if ans["length"] == 48
                            else "eos"
                            if ans["length"]
                            else "empty"
                        ),
                        "Unexpected stop",
                    )
                (directory / "source.png").write_bytes(original)
                cases[f"{task}/{name}"] = dict(
                    head=head,
                    task=task,
                    split=split,
                    ordinal=row["ordinal"],
                    id=row["id"],
                    group=row["group"],
                    source=row["source"],
                    page=row["input_page"],
                    answer=ans,
                    raw_answer=raw_answer,
                    raw_page=original_page,
                )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=PUB / "full_definition_count_cli"
    )
    out = parser.parse_args().output.resolve()
    if out.exists():
        parser.error("Choose a new output directory")
    affinity = sorted(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    limit = (cg / "memory.max").read_text().strip()
    data.check(
        len(affinity) == 1
        and limit.isdigit()
        and int(limit) <= 2 * 1024**3
        and (cg / "memory.swap.max").read_text().strip() == "0",
        "Use one CPU under 2 GiB with zero swap",
    )
    start = perf_counter()
    seal = manifest(RELEASE / "freeze.json", FREEZE_SHA)
    pins = seal["bindings"]
    fit_path = "models/full_definition_count/fit.json"
    fit = manifest(ROOT / fit_path, pins[fit_path])
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    env.pop("PYTHONPATH", None)
    deployment = {}
    with TemporaryDirectory(dir=out.parent) as tmp, TemporaryDirectory(
        dir=ROOT / "artifacts"
    ) as scratch:
        stage = Path(tmp) / "release"
        stage.mkdir()
        cases = sources(stage, pins)
        for task in TASKS:
            group = [(key, rec) for key, rec in cases.items() if rec["task"] == task]
            inputs = [str(stage / key / "source.png") for key, _ in group]
            # Discover dependencies on one real source. Repeat in a directory
            # containing only those project modules and mode-specific data.
            prog = [sys.executable, "-B", "-c", WORKER, task]
            first, _ = run([*prog, inputs[0]], ROOT, env)
            bundle = Path(scratch) / task
            files = set(first["project"]) | set(first["assets"])
            for k in sorted(files):
                dest = bundle / k
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(ROOT / k, dest)
            got, _ = run([*prog, *inputs], bundle, env)
            data.check(
                not got["escaped"]
                and got["assets"] == first["assets"]
                and got["project"] == first["project"],
                "Unstaged import or data access",
            )
            code = fingerprint([ROOT / p for p in got["project"]], ROOT)
            assets = fingerprint([ROOT / p for p in got["assets"]], ROOT)
            deployment[task] = dict(
                code=code,
                assets=assets,
                project_bytes=sum(v["bytes"] for v in (code | assets).values()),
                count_restore_s=got["count_restore"],
                head_restore_s=got["head_restore"],
                external_file_bytes=got["external"],
                external_bytes=sum(got["external"].values()),
                python=platform.python_version(),
                **{
                    k: got[k]
                    for k in (
                        "packages",
                        "modules",
                        "maps",
                        "torch",
                        "font",
                        "numpy",
                        "pillow",
                    )
                },
            )
            for i, (key, rec) in enumerate(group):
                warm = got["results"][i]
                dest = stage / key / "cli"
                rss = Path(scratch) / "rss"
                cmd = [
                    "/usr/bin/time",
                    "-f",
                    "%M",
                    "-o",
                    str(rss),
                    sys.executable,
                    "-m",
                    "scripts.define_counted_word",
                    inputs[i],
                    "--out-dir",
                    str(dest),
                ]
                if task == "unlisted":
                    cmd.append("--head-only")
                trace, wall = run(cmd, bundle, env)
                answer = rec["answer"].copy()
                digest = answer.pop("png")
                expected = dict(
                    **answer,
                    input_sha256=rec["source"],
                    page_sha256=rec["page"],
                    answer_sha256=digest,
                )
                data.check(
                    trace == json.loads((dest / "answer.json").read_bytes())
                    and warm["result"] == expected
                    and {
                        k: v
                        for k, v in trace.items()
                        if k not in ("seconds", "cpu_seconds", "head_and_page_seconds")
                    }
                    == expected
                    and (dest / "answer.png").read_bytes() == rec.pop("raw_answer"),
                    "Fresh or warm CLI answer differs",
                )
                raw_page = rec.pop("raw_page")
                data.check(
                    (dest / "page.png").read_bytes() == raw_page
                    if raw_page is not None
                    else not (dest / "page.png").exists(),
                    "CLI page presence or bytes differ",
                )
                rec["timing"] = dict(
                    cold_wall_s=wall,
                    cold_rss_kib=int(rss.read_text()),
                    first_after_load=warm["initial"],
                    warm=warm["warm"],
                )
        shutil.copyfile(
            data.PUBLIC / "WORDNET-LICENSE.txt", stage / "WORDNET-LICENSE.txt"
        )
        result = dict(
            freeze_sha256=FREEZE_SHA,
            fit_sha256=pins[fit_path],
            fit_files=len(fit["files"]),
            fit_bindings=len(fit["bindings"]),
            release_files=len(seal["files"]),
            release_bindings=len(pins),
            cases=cases,
            deployment=deployment,
            sample_files=fingerprint(
                [p for p in stage.rglob("*") if p.is_file()], stage
            ),
            reproducer_sha256=data.sha(Path(__file__)),
            helper_sha256=data.sha(ROOT / "scripts/replay_definition_count_cli.py"),
            affinity=affinity,
            memory_max=int(limit),
            swap_max=0,
            elapsed_s=perf_counter() - start,
        )
        write_json(stage / "replay.json", result)
        stage.rename(out)
    print(data.sha(out / "replay.json"))


if __name__ == "__main__":
    main()
