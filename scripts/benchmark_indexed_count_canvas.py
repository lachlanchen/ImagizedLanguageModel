"""Verify native word-rank identity and time complete page-to-answer predictions."""

import gzip
import json
import os
from pathlib import Path
import resource
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from ilm import masked_count_definition as canvas
from ilm.indexed_count_canvas import IndexedModel
from scripts.etym import affix_definition_data as data
from scripts.fit_masked_count_definition import FIT, OUT as RELEASE
from scripts.train_definition_count import bindings

PIN = "217c8a40f053681c26e9b6ed170772fec67d93840244e096915ce8014eb38362"
OUT = RELEASE.with_name("masked_count_index")


def verify_path(dense, indexed, raw, answer, mode):
    s0,s1 = dense.session(raw),indexed.session(raw)
    data.check(s0.surfaces==s1.surfaces and np.array_equal(s0.action_to_word,s1.action_to_word)
               and np.array_equal(s0.lengths(),s1.lengths()), "Different ranks or length")
    state = [None]*answer["length"]
    values = 0
    for decision in answer["trace"]:
        j,p = s0.select(state,mode)
        k,q = s1.select(state,mode)
        data.check(j==k==decision["position"] and p.tobytes()==q.tobytes(), "Different posterior")
        word = s0.surfaces[int(np.argmax(p))]
        data.check(word.hex()==decision["key"], "Different chosen surface")
        state[j] = word
        values += len(q)
    return values


def run():
    if OUT.exists() or len(os.sched_getaffinity(0))!=1:
        raise RuntimeError("Requires a fresh release and exactly one CPU")
    release = data.read(RELEASE/"freeze.json",PIN)
    for name,pin in release["files"].items():
        data.check(data.sha(RELEASE/name)==pin, "Changed release")
    rows = [json.loads(line) for line in gzip.decompress((RELEASE/"emissions.jsonl.gz").read_bytes()).splitlines()]
    with ZipFile(RELEASE/"pixels.zip") as z:
        blobs = {m[:-4]:z.read(m) for m in z.namelist()}
    data.check(all(data.digest(p)==k for k,p in blobs.items()) and len(rows)==48, "Changed inputs")
    models, restores = {}, {}
    for implementation, cls in (("dense",canvas.Model),("indexed",IndexedModel)):
        start = perf_counter()
        m = cls.load(FIT)
        restores[implementation] = dict(seconds=perf_counter()-start,index_seconds=getattr(m,"index_seconds",None))
        models[implementation] = m
    values = decisions = 0
    for row in rows:
        for mode in canvas.MODES:
            ans = row["arms"][mode]
            values += verify_path(models["dense"],models["indexed"],blobs[row["source"]],ans,mode)
            decisions += ans["length"]
    trials = []
    for rep in range(7):
        engines = list(models) if rep%2 else list(reversed(models))
        for implementation in engines:
            for mode in canvas.MODES:
                times = []
                for row in rows:
                    raw = blobs[row["source"]]
                    start = perf_counter()
                    answer = models[implementation].predict(raw,mode)
                    times.append(perf_counter()-start)
                    png = answer.pop("png")
                    expected = row["arms"][mode]
                    data.check(png==blobs[expected["png"]] and all(expected[k]==v for k,v in answer.items()),
                               "Different frozen output")
                trials.append(dict(repeat=rep,implementation=implementation,mode=mode,
                                   case_seconds=times,total_seconds=sum(times)))
    summary = {}
    for mode in canvas.MODES:
        times = {i: median(t["total_seconds"] for t in trials if t["repeat"] and
                           t["implementation"]==i and t["mode"]==mode) for i in models}
        summary[mode] = times | {"speedup":times["dense"]/times["indexed"]}
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        dest = Path(tmp)/"release"
        dest.mkdir()
        record = dict(restore=restores,trials=trials,summary=summary,ids=[r["id"] for r in rows],
                      decisions_compared=decisions,probabilities_compared=values,
                      peak_combined_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      affinity=sorted(os.sched_getaffinity(0)),bindings=bindings([FIT/"fit.json",RELEASE/"freeze.json",
                          data.ROOT/"references/masked_count_index_protocol.md",Path(__file__).resolve(),
                          data.ROOT/"ilm/indexed_count_canvas.py"]))
        (dest/"result.json").write_text(json.dumps(record,indent=2)+"\n")
        dest.rename(OUT)
    print(json.dumps(summary),data.sha(OUT/"result.json"),flush=True)


if __name__=="__main__":
    run()
