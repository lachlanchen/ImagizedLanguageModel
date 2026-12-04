"""Rebuild three addressed private crops and replay the four public scan-reader modes on CPU."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import fitz
from PIL import Image

from scripts.etym import printed_derivative_heads as sources
from scripts.etym.affix_definition_data import sha, check

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "references/evidence"
FROZEN = EVID / "printed_head_reading"
SOURCE = EVID / "printed_derivative_heads"
OBS = EVID / "printed_head_assessment"
FREEZE_SHA = "e556ae933c78a7ada0fe27161356b7949ab9a936449c082292a4b6cec468862c"
PREP_SHA = "888552b0bc18bea82e31a6bf4a02c625ce725de1eb76a8ea16d2cfa5b8db4e43"
BOOKS = {
    "jin-root": "金正基-英语词根词典.pdf",
    "jin-affix": "金正基-英语词缀词典.pdf",
    "ayto": "Word Origins.pdf",
}
MODES = ("greedy", "beam", "pooled", "literal")
DATA = (
    "models/dictionary_parts/scan_front.safetensors",
    "models/pictured_head_analysis/rules.json.gz",
    "models/pictured_head_analysis/fit.json",
    "data/raw/visual_action_semantics/wordnet.zip",
)

# Capture the actual imported project modules and opened data in a discovery
# process. In the isolated replay this same worker measures warm per-image calls.
WORKER = """
import importlib.util, json, os, sys, pathlib, resource, time
from hashlib import sha256
root=pathlib.Path.cwd().resolve()
opened=set()
def audit(event,args):
    if event=="open" and isinstance(args[0],(str,bytes)) and isinstance(args[1],str) and args[1].startswith("r"):
        p=pathlib.Path(os.fsdecode(args[0]))
        if not p.is_absolute(): p=root/p
        opened.add(p)
sys.addaudithook(audit)
import cv2, numpy, PIL, safetensors, torch
from scripts.define_from_scan import analyze
from ilm.printed_derivative import Reader
from ilm import derivative_ink as ink
torch.set_num_threads(1); cv2.setNumThreads(1)
start=time.perf_counter(); reader=Reader.load(); load_seconds=time.perf_counter()-start
cases=[]
for name in sys.argv[1:]:
    raw=pathlib.Path(name).read_bytes()
    # A separate replay validates native frames and all candidate analyses.
    all_result=reader.predict_all(raw)
    modes={}
    for mode in ("greedy","beam","pooled","literal"):
        times=[]
        for _ in range(3):
            start=time.perf_counter()
            images,trace=analyze(reader,raw,mode,analysis_only=True)
            times.append(time.perf_counter()-start)
        modes[mode]=dict(seconds=times,trace=trace)
    cases.append(dict(source=sha256(raw).hexdigest(),all_result=all_result,modes=modes))
modules=set()
for mod in tuple(sys.modules.values()):
    path=getattr(mod,"__file__",None)
    if not path: continue
    p=pathlib.Path(path).resolve()
    if p.suffix==".pyc": p=pathlib.Path(importlib.util.source_from_cache(str(p)))
    if p.is_relative_to(root) and p.suffix==".py" and p.is_file(): modules.add(str(p.relative_to(root)))
opened_assets=sorted(str(p.relative_to(root)) for p in opened if p.is_relative_to(root) and
                      str(p.relative_to(root)).startswith(("models/","data/")) and p.suffix not in (".py",".pyc"))
font=pathlib.Path(ink.FONTS["primary"])
print(json.dumps(dict(modules=sorted(modules),opened_assets=opened_assets,cases=cases,load_seconds=load_seconds,
    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,python=sys.version.split()[0],
    packages={x.__name__:x.__version__ for x in (cv2,numpy,PIL,safetensors,torch)},
    primary_font=dict(name=font.name,bytes=font.stat().st_size,sha256=sha256(font.read_bytes()).hexdigest()),
    visual_init="ilm.visual_lm" in sys.modules,threads=torch.get_num_threads(),device=str(next(reader.front.parameters()).device))))
"""


def read(path, pin):
    check(sha(path) == pin, "Changed input " + str(path))
    return json.loads(path.read_bytes())


def verify_files(folder, bound):
    for name, pin in bound.items():
        path = (folder / name).resolve()
        check(
            path.is_relative_to(folder) and sha(path) == pin,
            "Changed bound member " + name,
        )


def lines(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def recover(book, loc, edition, directory):
    pdf = directory / BOOKS[book]
    check(sha(pdf) == edition["pdf_sha256"], "Original PDF does not match edition")
    with fitz.open(pdf) as doc:
        page = doc[loc["page"] - 1]
        if book == "ayto":
            pix = page.get_pixmap(
                matrix=fitz.Matrix(3, 3),
                colorspace=fitz.csGRAY,
                alpha=False,
                clip=fitz.Rect(loc["box"]),
            )
            crop = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        else:
            scale = 1600 / page.rect.width
            pix = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False
            )
            crop = Image.frombytes("L", (pix.width, pix.height), pix.samples).crop(
                tuple(loc["pixel_box"])
            )
    out = BytesIO()
    crop.save(out, format="PNG")
    raw = out.getvalue()
    original = sources.png(loc["png"])
    check(
        raw == original and sha256(raw).hexdigest() == loc["png"],
        "Original PDF crop differs from signed PNG",
    )
    with Image.open(BytesIO(original)) as im:
        check(
            im.mode == "L"
            and im.size == crop.size == (loc["width"], loc["height"])
            and im.tobytes() == crop.tobytes(),
            "Original gray raster differs",
        )
    return raw, dict(
        page=loc["page"],
        entry=loc["entry"],
        publisher_ordinal=loc["ordinal"],
        box=loc["box"],
        pixel_box=loc.get("pixel_box"),
        size=list(crop.size),
        png_sha256=loc["png"],
        raster_sha256=sha256(crop.tobytes()).hexdigest(),
        pdf_sha256=edition["pdf_sha256"],
    )


def invoke(args, directory, env):
    start = perf_counter()
    proc = subprocess.run(args, cwd=directory, env=env, capture_output=True, text=True)
    elapsed = perf_counter() - start
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2500:])
    return json.loads(proc.stdout), elapsed


def stage_files(stage, paths):
    for rel in paths:
        src = ROOT / rel
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)


def output_strips(files, trace, row, mode):
    from ilm import derivative_ink as ink

    result = dict(row["arms"][mode])
    head_hash = result.pop("canonical_head_png")
    check(
        trace["analysis"] == result
        and trace["page_status"] == "analysis_only"
        and trace["mode"] == mode
        and trace["input_sha256"] == row["source"],
        "Frozen arm differs",
    )
    expected = {"head.png": ink.answer(result["head"])}
    for key in ("base", "affix"):
        if result[key]:
            expected[key + ".png"] = ink.answer(result[key])
    check(
        files == expected
        and sha256(files["head.png"]).hexdigest() == head_hash
        and trace["files"] == {k: sha256(v).hexdigest() for k, v in files.items()},
        "Returned field strips or original canonical head differ",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--output", type=Path, default=EVID / "printed_head_cli_replay")
    args = parser.parse_args()
    seal = read(FROZEN / "freeze.json", FREEZE_SHA)
    verify_files(ROOT, seal["bindings"])
    verify_files(FROZEN, seal["files"])
    prep = read(SOURCE / "preparation.json", PREP_SHA)
    verify_files(SOURCE, prep["files"])
    check(seal["preparation_sha256"] == PREP_SHA, "Different preparation")
    reservation = read(OBS / "reservation.json", seal["reservation_sha256"])
    observations = lines(OBS / "observations.jsonl.gz")
    check(
        sha(OBS / "observations.jsonl.gz") == reservation["rows_sha256"],
        "Changed observation roster",
    )
    emissions = {rec["source"]: rec for rec in lines(FROZEN / "emissions.jsonl.gz")}
    selected = []
    seen = set()
    figures = {}
    cases = {}
    for book in BOOKS:
        rows = [
            r for r in observations if r["book"] == book and r["source"] not in seen
        ]
        if not rows:
            cases[book] = {"status": "no_distinct_available_crop"}
            continue
        r = min(
            rows,
            key=lambda r: (
                r["location"]["locator"]["ordinal"],
                r["split"],
                r["ordinal"],
                r["id"],
            ),
        )
        loc = r["location"]["locator"]
        raw, native = recover(book, loc, prep["editions"][book], args.pdf_dir)
        check(
            native["png_sha256"] == r["source"] in emissions, "Detached selected source"
        )
        cases[book] = dict(
            source=r["source"], row=r["id"], split=r["split"], native=native, modes={}
        )
        selected.append((book, raw))
        seen.add(r["source"])
    # The temporary directory resides on the repository filesystem. Each model
    # asset is hard linked once. The new package root has no private source bank.
    with TemporaryDirectory(dir=ROOT / "artifacts") as tmp:
        temp = Path(tmp)
        stage = temp / "isolated"
        stage.mkdir()
        names = []
        for book, raw in selected:
            p = temp / (book + ".png")
            p.write_bytes(raw)
            names.append(str(p))
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        probe, _ = invoke([sys.executable, "-c", WORKER, names[0]], ROOT, env)
        modules = probe["modules"]
        assets = sorted(set(probe["opened_assets"]) | set(DATA))
        # A namespace directory's empty initializer may not appear as a normal
        # import in editable installations. Preserve any on the observed path.
        supplied = set(modules)
        for rel in modules:
            for part in Path(rel).parents:
                init = part / "__init__.py"
                if part != Path(".") and (ROOT / init).is_file():
                    supplied.add(str(init))
        stage_files(stage, sorted(supplied | set(assets)))
        warm, worker_seconds = invoke(
            [sys.executable, "-c", WORKER, *names], stage, env
        )
        check(
            warm["device"] == "cpu"
            and warm["threads"] == 1
            and warm["modules"] == modules
            and warm["opened_assets"] == probe["opened_assets"],
            "Isolated runtime differs",
        )
        for i, (book, raw) in enumerate(selected):
            record = cases[book]
            expected = emissions[record["source"]]
            w = warm["cases"][i]
            all_result = w["all_result"]
            check(
                w["source"] == all_result["input_sha256"] == expected["source"]
                and all_result["frame_weights_sha256"]
                == expected["frame_weights_sha256"]
                and all_result["certificate"] == expected["certificate"],
                "Optical frames or candidate certificate differ",
            )
            record.update(
                frame_weights_sha256=expected["frame_weights_sha256"],
                certificate_sha256=sha256(
                    json.dumps(expected["certificate"], sort_keys=True).encode()
                ).hexdigest(),
            )
            for mode in MODES:
                dest = temp / (book + "-" + mode)
                rss = temp / "rss"
                cmd = [
                    "/usr/bin/time",
                    "-f",
                    "%M",
                    "-o",
                    str(rss),
                    sys.executable,
                    "-m",
                    "scripts.define_from_scan",
                    names[i],
                    "--mode",
                    mode,
                    "--analysis-only",
                    "--out-dir",
                    str(dest),
                ]
                trace, wall = invoke(cmd, stage, env)
                check(
                    trace
                    == json.loads((dest / "analysis.json").read_bytes())
                    == w["modes"][mode]["trace"],
                    "Fresh CLI/warm prediction differs",
                )
                check(
                    all_result["arms"][mode] == trace["analysis"],
                    "Standalone all-arm decision differs",
                )
                files = {
                    p.name: p.read_bytes()
                    for p in dest.iterdir()
                    if p.name != "analysis.json"
                }
                output_strips(files, trace, expected, mode)
                for blob in files.values():
                    figures[sha256(blob).hexdigest() + ".png"] = blob
                record["modes"][mode] = dict(
                    analysis=trace["analysis"],
                    pngs=trace["files"],
                    cold_cli_wall_s=wall,
                    fresh_cli_peak_rss_kib=int(rss.read_text()),
                    warm_analyze_s=w["modes"][mode]["seconds"],
                )
        check(
            not (seen & {k[:-4] for k in figures}), "A source image cannot be published"
        )
        deploy = {
            k: dict(bytes=(ROOT / k).stat().st_size, sha256=sha(ROOT / k))
            for k in sorted(supplied | set(assets))
        }
        runtime = {
            k: v
            for k, v in warm.items()
            if k not in ("cases", "modules", "opened_assets")
        }
        runtime.update(
            shared_asset_bytes=sum(deploy[p]["bytes"] for p in assets),
            project_code_bytes=sum(deploy[p]["bytes"] for p in supplied),
            project_total_bytes=sum(v["bytes"] for v in deploy.values()),
            assets=assets,
            files=deploy,
            discovery_observed_assets=probe["opened_assets"],
            fresh_interpreter_per_cli=True,
            measurement="Warm filesystem; fresh CLI includes interpreter, model restore and all output files. Three warm analyze calls per mode include image decode, inference and optical strip generation. Model already loaded, no file writes.",
            all_warm_worker_s=worker_seconds,
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(out / "strips.zip", "w") as archive:
        for name, blob in sorted(figures.items()):
            archive.writestr(ZipInfo(name), blob, compress_type=ZIP_DEFLATED)
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    receipt = dict(
        preparation=PREP_SHA,
        freeze=FREEZE_SHA,
        reservation=seal["reservation_sha256"],
        cases=cases,
        selection="Earliest enrolled publisher ordinal per book across both folds; skip previously selected original crop SHA. Original request order breaks repeated-address ties.",
        data_scope="Enrolled source PNGs and archived predictions. Analysis-only; no base gloss or derivative target.",
        deployment=runtime,
        bindings_verified=len(seal["bindings"]),
        release_files_verified=len(seal["files"]),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        memory_max=(cg / "memory.max").read_text().strip(),
        swap_max=(cg / "memory.swap.max").read_text().strip(),
        audit_code_sha256=sha(Path(__file__)),
        measured_elapsed_s=perf_counter() - START,
        peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        strip_archive_sha256=sha(out / "strips.zip"),
        produced_distinct_pngs=len(figures),
    )
    (out / "replay.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
    print(
        sha(out / "replay.json"),
        runtime["project_total_bytes"],
        len(cases),
        len(figures),
    )


if __name__ == "__main__":
    START = perf_counter()
    main()
