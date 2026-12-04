"""Fit a counted word canvas and freeze the three methods on authentic new pages."""

import argparse
import gzip
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile, ZIP_STORED

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm import masked_count_definition as canvas
from ilm.definition_count_sparse import SparseModel
from scripts.etym import affix_definition_data as data
from scripts.etym import masked_count_definition_data as panel
from scripts.full_definition_count import FULL
from scripts.train_definition_count import bindings, encode, source_image
from scripts.write_masked_count_definition import FIT

OUT = panel.PUBLIC.with_name("masked_count_definition")
RESERVATION = OUT.with_name("masked_count_definition_assessment")/"reservation.json"
ASSESS_SHA = "d16160b394fa70f6cfc15a0dffeeaab82883cde57db3c4cef59ac700da398308"
AR_SHA = "27333c69e90fbd255051ef68635556e4069557063692df02825ca2a9c91bc9b1"
AVAIL = panel.PUBLIC/"availability.json"
PROTOCOL = data.ROOT/"references/masked_count_definition_protocol.md"


def dump(path, obj):
    path.write_bytes(json.dumps(obj, ensure_ascii=False, separators=(",",":"), allow_nan=False).encode()+b"\n")


def fit(availability_sha):
    if FIT.exists():
        raise FileExistsError(FIT)
    data.read(RESERVATION, ASSESS_SHA)
    panel.manifest()
    qualification = data.read(AVAIL, availability_sha)
    data.check(qualification["qualified"], "Fresh independent reference cohort did not qualify")
    original = data.read(FULL/"fit.json", AR_SHA)
    source_path = data.PUBLIC/"fit.jsonl.gz"
    data.check(data.sha(source_path) == original["bindings"][str(source_path.relative_to(data.ROOT))],
               "Original full training sources changed")
    pins = bindings([Path(__file__).resolve(), Path(canvas.__file__), Path(native.__file__), Path(ink.__file__),
                     data.ROOT/"scripts/write_masked_count_definition.py", PROTOCOL, source_path, data.RECEIPT,
                     data.ROOT/"references/masked_count_definition_assessment_protocol.md", RESERVATION,
                     panel.SOURCES, AVAIL, FULL/"fit.json"])
    start, cpu = perf_counter(), process_time()
    trainer = canvas.Trainer()
    rows = senses = 0
    for row in data.train():
        page = native.Page.read(source_image(row))
        for text in row["definitions"]:
            trainer.observe(page,native.target_words(ink.answer(text)))
            senses += 1
        rows += 1
    data.check((rows,senses) == (7754,13019), "Incomplete source traversal")
    with TemporaryDirectory(dir=FIT.parent) as directory:
        stage = Path(directory)/"model"
        stage.mkdir()
        state = stage/"counts.json.gz"
        with state.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=5) as zipped:
            zipped.write(encode(trainer.state()))
        receipt = dict(files={state.name:data.sha(state)},bindings=pins,rows=rows,senses=senses,
                       admitted=sum(trainer.lengths[""].values()), excluded_by_length=dict(trainer.excluded),
                       positions=trainer.positions,literals=len(trainer.words),tables=len(trainer.tables),
                       elapsed_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       affinity=sorted(os.sched_getaffinity(0)))
        dump(stage/"fit.json", receipt)
        del trainer
        canvas.Model.load(stage)
        data.check(all(data.sha(data.ROOT/k)==v for k,v in pins.items()), "A training binding changed")
        stage.rename(FIT)
    print(data.sha(FIT/"fit.json"),flush=True)


def freeze(fit_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    receipt = data.read(FIT/"fit.json",fit_sha)
    data.read(FULL/"fit.json",AR_SHA)
    pins = receipt["bindings"] | bindings([FIT/"fit.json",FIT/"counts.json.gz",FULL/"ordered.json.gz",
                                           Path(panel.__file__),panel.PUBLIC/"pixels.zip",
                                           data.ROOT/"ilm/definition_count_sparse.py"])
    start = perf_counter()
    model = canvas.Model.load(FIT)
    canvas_load = perf_counter()-start
    start = perf_counter()
    ar = SparseModel.load(FULL,"ordered")
    ar_load = perf_counter()-start
    cases, pixels, timings = [], {}, []
    for split in data.SPLITS:
        rows = list(panel.inputs(split))
        data.check(len(rows)==24 and [r["ordinal"] for r in rows]==list(range(24)), "Different enrollment")
        for src in rows:
            raw = src["png"]
            pixels[src["source"]] = raw
            arms = {}
            for mode in (*canvas.MODES, "autoregressive"):
                start, cpu = perf_counter(), process_time()
                reply = ar.predict(raw) if mode=="autoregressive" else model.predict(raw,mode)
                timings.append(dict(split=split, id=src["id"], mode=mode, seconds=perf_counter()-start,
                                    cpu_seconds=process_time()-cpu))
                output = reply.pop("png")
                address = data.digest(output)
                data.check(ink.read_answer(output)==reply["text"], "Different emitted ink")
                pixels[address] = output
                arms[mode] = dict(**reply, png=address)
            data.check(arms["infill"]["planned_length"]==arms["left"]["planned_length"], "Inconsistent length")
            cases.append({k:src[k] for k in ("id","group","source","ordinal","split")} | {"arms":arms})
    with TemporaryDirectory(dir=OUT.parent) as directory:
        stage = Path(directory)/"release"
        stage.mkdir()
        (stage/"emissions.jsonl.gz").write_bytes(gzip.compress(b"".join(map(encode,cases)),mtime=0))
        with ZipFile(stage/"pixels.zip","w",ZIP_STORED) as archive:
            for address,png in pixels.items():
                archive.writestr(address+".png",png)
        dump(stage/"cost.json",dict(cases=timings,canvas_restore_seconds=canvas_load,ar_restore_seconds=ar_load,
                                   affinity=sorted(os.sched_getaffinity(0)),
                                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        files = {p.name:data.sha(p) for p in stage.iterdir()}
        data.check(all(data.sha(data.ROOT/k)==v for k,v in pins.items()), "A source binding changed")
        dump(stage/"freeze.json",dict(bindings=pins, files=files, n=len(cases), order="DEV then TEST, by ordinal"))
        stage.rename(OUT)
    print(data.sha(OUT/"freeze.json"),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("fit","freeze"))
    p.add_argument("external_sha256")
    args = p.parse_args()
    data.check(len(os.sched_getaffinity(0))==1, "Pin exactly one CPU")
    (fit if args.step=="fit" else freeze)(args.external_sha256)
