"""Seal the word-spelling mixture on the 48 original pages before joining reference scores."""

import argparse
from collections import Counter
import gzip
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile, ZIP_STORED

from ilm import derivative_ink as ink
from ilm import open_count_canvas as opened
from scripts.etym import affix_definition_data as data
from scripts.fit_masked_count_definition import FIT, FULL, OUT as CLOSED
from scripts.train_definition_count import encode, bindings

OUT = CLOSED.with_name("open_count_canvas")
PIN = "217c8a40f053681c26e9b6ed170772fec67d93840244e096915ce8014eb38362"


def run(code_pin, prior_pin):
    if OUT.exists() or len(os.sched_getaffinity(0))!=1:
        raise RuntimeError("Requires a fresh release and one CPU")
    prior = data.ROOT/"models/open_count_canvas/spelling.json"
    code = Path(opened.__file__).resolve()
    data.check(data.sha(prior)==prior_pin and data.sha(code)==code_pin,"Wrong open predictor or prior")
    original = data.read(CLOSED/"freeze.json",PIN)
    for name,pin in original["files"].items():
        data.check(data.sha(CLOSED/name)==pin,"Original release changed")
    pins = original["bindings"] | bindings([code,prior,Path(__file__).resolve(),CLOSED/"freeze.json",
        data.ROOT/"references/open_canvas_protocol.md", data.ROOT/"ilm/indexed_count_canvas.py",
        data.ROOT/"scripts/write_open_count_definition.py",FIT/"fit.json",FULL/"fit.json"])
    start=perf_counter()
    model=opened.Model.load(FIT,prior)
    restore=perf_counter()-start
    cases, pixels, costs, parity = [], {}, [], Counter()
    with ZipFile(CLOSED/"pixels.zip") as archive:
        for row in data.records(CLOSED/"emissions.jsonl.gz",original["files"]["emissions.jsonl.gz"]):
            raw=archive.read(row["source"]+".png")
            data.check(data.digest(raw)==row["source"],"Wrong source")
            pixels[row["source"]]=raw
            arms={}
            for mode in ("infill","left"):
                start,cpu=perf_counter(),process_time()
                answer=model.predict(raw,mode)
                costs.append(dict(id=row["id"],split=row["split"],mode=mode,seconds=perf_counter()-start,
                                  cpu_seconds=process_time()-cpu))
                output=answer.pop("png")
                data.check(ink.read_answer(output)==answer["text"],"Incorrect emitted words")
                key=data.digest(output)
                reference=row["arms"][mode]
                preserved=output==archive.read(reference["png"]+".png") and answer["stop"]==reference["stop"]
                order=[x["position"] for x in answer["trace"]]==[x["position"] for x in reference["trace"]]
                parity[mode,"same_answer_and_stop"]+=int(preserved)
                parity[mode,"same_order"]+=int(order)
                pixels[key]=output
                arms[mode]=dict(**answer,png=key,original_answer_and_stop=preserved,original_reveal_order=order)
            cases.append({k:row[k] for k in ("id","group","split","ordinal","source")}|{"arms":arms})
    data.check(len(cases)==48,"Incomplete panel")
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage=Path(tmp)/"release"
        stage.mkdir()
        (stage/"emissions.jsonl.gz").write_bytes(gzip.compress(b"".join(map(encode,cases)),mtime=0))
        with ZipFile(stage/"pixels.zip","w",ZIP_STORED) as archive:
            for key,raw in pixels.items():
                archive.writestr(key+".png",raw)
        (stage/"cost.json").write_bytes(encode(dict(cases=costs,restore_seconds=restore,
            affinity=sorted(os.sched_getaffinity(0)),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
        files={p.name:data.sha(p) for p in stage.iterdir()}
        data.check(all(data.sha(data.ROOT/k)==v for k,v in pins.items()),"Changed source binding")
        (stage/"freeze.json").write_bytes(encode(dict(files=files,bindings=pins,original=PIN,n=len(cases),
            parity={mode:{key:parity[mode,key] for key in ("same_answer_and_stop","same_order")}
                    for mode in ("infill","left")})))
        stage.rename(OUT)
    print(data.sha(OUT/"freeze.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code_sha")
    parser.add_argument("prior_sha")
    args=parser.parse_args()
    run(args.code_sha,args.prior_sha)
