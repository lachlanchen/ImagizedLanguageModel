"""Time and byte-check the complete public image-to-image operation on one CPU core."""
import os
import platform
import time
from zipfile import ZipFile

if __name__=="__main__":
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["CUDA_VISIBLE_DEVICES"]=""

import numpy as np
import PIL
import torch
from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
from scripts.evaluate_visual_clause_boundary import ARMS,EVIDENCE,MODEL,WORK
from scripts.evaluate_visual_clause_split import as_png,check,digest,file_hash,grouped_picture,load,raster,write_json


def main():
    dest=EVIDENCE/"cpu_replay.json"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if len(os.sched_getaffinity(0))!=1:
        raise RuntimeError("One-core measurement requires a pinned core")
    check(WORK/"ledger.json",load(WORK/"prediction_freeze.json")["files"]["ledger.json"])
    inputs=load(WORK/"inputs.json")[:128]
    ledger=load(WORK/"ledger.json")[:128]
    writers={arm:ClauseBoundaryWriter(MODEL,arm) for arm in ARMS}
    timings={arm:[] for arm in ARMS}
    with torch.inference_mode(), ZipFile(WORK/"inputs.zip") as archive:
        first=archive.read(inputs[0]["member"])
        for writer in writers.values():
            groups,_=writer.answer(raster(first))
            as_png(grouped_picture(groups))
        for i,(src,case) in enumerate(zip(inputs,ledger,strict=True)):
            raw=archive.read(src["member"])
            assert digest(raw)==case["source_png"]==src["png"] and src["case"]==case["case"]
            for j in range(len(ARMS)):
                arm=ARMS[(i+j)%len(ARMS)]
                start=time.perf_counter_ns()
                groups,_=writers[arm].answer(raster(raw))
                output=as_png(grouped_picture(groups))
                timings[arm].append((time.perf_counter_ns()-start)/1e6)
                assert digest(output)==case["arms"][arm]["png"]
    payload={p.name:p.stat().st_size for p in (MODEL/"operations.zip",MODEL/"config.json",MODEL/"boundary.safetensors")}
    write_json(dest,dict(protocol=file_hash(EVIDENCE.parent.parent/"visual_clause_boundary_cost_protocol.md"),
                         ledger=file_hash(WORK/"ledger.json"),sources=len(inputs),outputs=sum(map(len,timings.values())),
                         core=list(os.sched_getaffinity(0)),runtime=dict(python=platform.python_version(),
                         torch=torch.__version__,pillow=PIL.__version__,numpy=np.__version__),
                         payload=payload,learned_bytes=sum(payload.values()),unit="milliseconds per original input PNG to encoded output PNG",
                         arms={a:dict(median=float(np.median(t)),p95=float(np.quantile(t,.95)),all_ms=t) for a,t in timings.items()}))


if __name__=="__main__":
    main()
