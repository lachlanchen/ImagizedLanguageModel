"""Check the scan-to-count CLI on prior PDF crops with verified base lookups."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data
from scripts.replay_definition_count_cli import fingerprint, manifest, run, write_json
from scripts.replay_printed_head_cli import BOOKS, PREP_SHA, recover

ROOT = data.ROOT
EVID = ROOT / "references/evidence"
PRIOR = EVID / "printed_head_cli_replay/replay.json"
PRIOR_SHA = "188307d39f1dc84612bceaf27ec90e1df81b80d01350cab32458f221e676857e"
PAGES = EVID / "printed_head_pages/result.json"
PAGES_SHA = "56f5d05c2a0b3fccbc3786fea090dd43b3ea4f5835cfa4863ccb9740702c7e92"
FULL = ROOT / "models/full_definition_count/fit.json"
FULL_SHA = "27333c69e90fbd255051ef68635556e4069557063692df02825ca2a9c91bc9b1"
ASSESS = EVID / "visual_derivative_assessment/reservation.json"
CONTRAST = EVID / "visual_derivative_contrast/reservation.json"

WARMER = """
import json, os, sys, time
from pathlib import Path
root=Path.cwd().resolve()
assets=set()
def opened(event,args):
    if event=="open" and isinstance(args[0],(str,bytes)):
        p=Path(os.fsdecode(args[0]))
        if not p.is_absolute(): p=root/p
        if p.is_relative_to(root) and p.relative_to(root).parts[:1] in (("models",),("data",)):
            assets.add(str(p.relative_to(root)))
sys.addaudithook(opened)
from scripts import define_from_scan_count as app
app.torch.set_num_threads(1)
app.cv2.setNumThreads(1)
start=time.perf_counter()
reader=app.Reader.load()
scan_restore=time.perf_counter()-start
start=time.perf_counter()
writer=app.SparseModel.load(app.FULL,"ordered")
write_restore=time.perf_counter()-start
cases=[]
for path in sys.argv[1:]:
    raw=Path(path).read_bytes()
    calls=[]
    records=[]
    for _ in range(4):
        start=time.perf_counter()
        files,tr=app.define(raw,reader,writer)
        calls.append(time.perf_counter()-start)
        records.append(tr)
        if set(files)!=set(tr["files"]): raise RuntimeError("Image set differs")
    if any(tr!=records[0] for tr in records): raise RuntimeError("Repeated decisions differ")
    cases.append(dict(trace=records[0],first_s=calls[0],warm_s=calls[1:]))
mods=set()
for m in tuple(sys.modules.values()):
    fn=getattr(m,"__file__",None)
    if fn:
        p=Path(fn).resolve()
        if p.is_relative_to(root) and p.suffix==".py" and p.is_file(): mods.add(str(p.relative_to(root)))
print(json.dumps(dict(cases=cases,assets=sorted(assets),code=sorted(mods),scan_restore_s=scan_restore,writer_restore_s=write_restore,device=str(next(reader.front.parameters()).device))))
"""


def eligible():
    prior = data.read(PRIOR, PRIOR_SHA)
    pages = manifest(PAGES, PAGES_SHA)
    data.check(
        prior["freeze"] == pages["native_sha256"] and prior["preparation"] == PREP_SHA,
        "Different previous crops",
    )
    for rel, spec in prior["deployment"]["files"].items():
        data.check(
            data.sha(ROOT / rel) == spec["sha256"], "Printed reader dependency changed"
        )
    ledger = list(
        data.records(PAGES.parent / "rows.jsonl.gz", pages["files"]["rows.jsonl.gz"])
    )
    preparation = data.read(
        EVID / "printed_derivative_heads/preparation.json", PREP_SHA
    )
    pri = data.read(
        ASSESS, "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"
    )
    pairs = data.read(
        CONTRAST, "6e7e336ca6c5bb9c16a96ae372a9c477b076671e2c1ff128341d84af9e78256f"
    )
    measured = {r["id"] for rows in pri["cases"].values() for r in rows}
    measured.update(
        m["id"] for rows in pairs["cases"].values() for g in rows for m in g["members"]
    )
    excluded = {}
    admitted = {}
    for book in BOOKS:
        old = prior["cases"][book]
        row = next(
            r
            for r in ledger
            if (r["book"], r["id"], r["crop"]) == (book, old["row"], old["source"])
        )
        safe = row["arms"]["greedy"]
        if (
            safe["status"] != "rendered"
            or not safe["base_sense"]
            or row["id"] in measured
        ):
            excluded[book] = (
                safe["status"]
                if row["id"] not in measured
                else "reserved_meaning_panel"
            )
            continue
        fields = old["modes"]["greedy"]["analysis"]
        data.check(
            all(fields[k] == safe[k] for k in ("head", "base", "affix")),
            "Different prior greedy analysis",
        )
        admitted[book] = (old, safe, preparation["editions"][book])
    return admitted, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument(
        "--output", type=Path, default=EVID / "printed_count_definition"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error("Choose a new directory")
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
        "Expected one core, at most 2 GiB and zero swap",
    )
    start = perf_counter()
    manifest(FULL, FULL_SHA)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONPATH", None)
    admitted, excluded = eligible()
    with TemporaryDirectory(dir=out.parent) as tmp, TemporaryDirectory(
        dir=ROOT / "artifacts"
    ) as priv:
        private = Path(priv)
        stage = Path(tmp) / "release"
        stage.mkdir()
        cases = {}
        samples = []
        for book, (old, safe, edition) in admitted.items():
            n = old["native"]
            loc = dict(
                **n,
                png=old["source"],
                width=n["size"][0],
                height=n["size"][1],
                ordinal=n["publisher_ordinal"],
            )
            raw, native = recover(book, loc, edition, args.pdf_dir)
            data.check(native == n, "Private PDF crop or pixels changed")
            original = private / (book + ".png")
            original.write_bytes(raw)
            samples.append(str(original))
            optical = [
                sys.executable,
                "-m",
                "scripts.define_from_scan",
                str(original),
                "--mode",
                "greedy",
            ]
            check, _ = run(
                [
                    *optical,
                    "--analysis-only",
                    "--out-dir",
                    str(private / (book + "-check")),
                ],
                ROOT,
                env,
            )
            data.check(
                check["analysis"] == old["modes"]["greedy"]["analysis"]
                and check["analysis"]["base"] == safe["base"],
                "Live base was not previously opened; stop before lookup",
            )
            baseline = private / (book + "-scan")
            orig, scan_s = run([*optical, "--out-dir", str(baseline)], ROOT, env)
            page = (baseline / "page.png").read_bytes()
            address = orig["base_sense"]
            data.check(
                orig["analysis"] == check["analysis"]
                and address["address"] == safe["base_sense"]
                and data.digest(address["text"].encode()) == safe["base_gloss_sha256"]
                and data.digest(page) == safe["page"],
                "Different base sense or page",
            )
            comparison = private / (book + "-dense")
            dense, dense_s = run(
                [
                    sys.executable,
                    "-m",
                    "scripts.define_counted_word",
                    str(baseline / "page.png"),
                    "--out-dir",
                    str(comparison),
                ],
                ROOT,
                env,
            )
            destination = stage / book
            rss = private / "rss"
            result, wall = run(
                [
                    "/usr/bin/time",
                    "-f",
                    "%M",
                    "-o",
                    str(rss),
                    sys.executable,
                    "-m",
                    "scripts.define_from_scan_count",
                    str(original),
                    "--out-dir",
                    str(destination),
                ],
                ROOT,
                env,
            )
            data.check(
                result == json.loads((destination / "answer.json").read_bytes())
                and result["analysis"] == orig["analysis"]
                and result["base_sense"] == address
                and result["input_sha256"] == old["source"],
                "Product analysis or original input differs",
            )
            data.check(
                (destination / "head.png").read_bytes()
                == (baseline / "head.png").read_bytes()
                == ink.answer(safe["head"])
                and (destination / "page.png").read_bytes()
                == page
                == (comparison / "page.png").read_bytes(),
                "Staged head or page differs",
            )
            answer = (destination / "answer.png").read_bytes()
            data.check(
                answer
                == (comparison / "answer.png").read_bytes()
                == ink.answer(result["text"])
                and result["text"] == ink.read_answer(answer)
                and all(
                    result[k] == dense[k] for k in ("text", "stop", "length", "status")
                )
                and dense["answer_sha256"] == result["files"]["answer.png"]
                and result["files"]
                == {p.name: data.sha(p) for p in destination.glob("*.png")},
                "Dense answer, stop or sparse product files differ",
            )
            data.check(
                old["source"] not in result["files"].values(),
                "A private input crop would be exported",
            )
            cases[book] = dict(
                source_sha256=old["source"],
                id=old["row"],
                pdf_page=n["page"],
                pdf_sha256=n["pdf_sha256"],
                result=result,
                fresh_s=wall,
                rss_kib=int(rss.read_text()),
                two_process_scan_s=scan_s,
                two_process_dense_s=dense_s,
            )
        warm, _ = run([sys.executable, "-c", WARMER, *samples], ROOT, env)
        for (book, rec), got in zip(cases.items(), warm["cases"], strict=True):
            data.check(
                got["trace"] == rec["result"], "Warm and fresh product results differ"
            )
            rec.update(first_after_restore_s=got["first_s"], warm_s=got["warm_s"])
        project = fingerprint([ROOT / p for p in warm["code"] + warm["assets"]], ROOT)
        data.check(warm["device"] == "cpu", "Expected CPU inference")
        shutil.copyfile(
            data.PUBLIC / "WORDNET-LICENSE.txt", stage / "WORDNET-LICENSE.txt"
        )
        receipt = dict(
            prior_cli_sha256=PRIOR_SHA,
            prior_page_sha256=PAGES_SHA,
            full_fit_sha256=FULL_SHA,
            cases=cases,
            excluded=excluded,
            source_files={
                str(p.relative_to(ROOT)): data.sha(p)
                for p in (
                    Path(__file__).resolve(),
                    ROOT / "scripts/define_from_scan_count.py",
                    ROOT / "ilm/definition_count_sparse.py",
                    ROOT / "scripts/define_from_scan.py",
                    ROOT / "scripts/define_counted_word.py",
                    ROOT / "scripts/replay_printed_head_cli.py",
                    ROOT / "scripts/replay_definition_count_cli.py",
                    ASSESS,
                    CONTRAST,
                )
            },
            project=project,
            assets=warm["assets"],
            project_bytes=sum(v["bytes"] for v in project.values()),
            device=warm["device"],
            scan_restore_s=warm["scan_restore_s"],
            writer_restore_s=warm["writer_restore_s"],
            affinity=affinity,
            limit_bytes=int(limit),
            swap_max=0,
            elapsed_s=perf_counter() - start,
        )
        write_json(stage / "replay.json", receipt)
        stage.rename(out)
    print(data.sha(out / "replay.json"))


if __name__ == "__main__":
    main()
