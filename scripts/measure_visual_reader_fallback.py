"""Enroll original image questions, calibrate routing, then score all three readers."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from scripts.answer_page_with_fallback import PageReader, RESERVATION, digest
from scripts.answer_optical_passage_qa import RELEASE, PARENT
from scripts.evaluate_optical_passage_qa import metrics, save_page
from scripts.train_optical_passage_qa import Face,FACES,corpus

OUT=RESERVATION.parent
MODES=["native","qwen","hybrid"]
SEED=20261221


def write(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")


def enroll(data):
    excluded={row["page"] for row in json.loads(Path("references/evidence/visual_page_reuse/questions.json").read_text())}
    calib=[]
    seen=set()
    for r in data["rows"]:
        if r[0]=="reserved" and r[2] not in seen:
            calib.append(r)
            seen.add(r[2])
            if len(calib)==256: break
    counts=Counter()
    test=[]
    def rank(row):
        return hashlib.sha256(("ilm-image-fallback-v1:"+row[3]).encode()).digest()
    for r in sorted((r for r in data["rows"] if r[0]=="dev"), key=rank):
        if counts[r[1]]<3 and r[2] not in excluded:
            counts[r[1]]+=1
            excluded.add(r[2])
            test.append(r)
            if len(test)==96:break
    assert len(calib)==256 and len(test)==96
    return calib,test


def prepare(row,folder,pages,face,atlas):
    from scripts.read_page_questions import read_image
    p,q=(folder/(row[3]+suffix+".png") for suffix in ("-p","-q"))
    for text,path in [(pages[row[2]],p),(row[4],q)]:
        save_page(text,path,face)
        assert atlas.decode(read_image(path,None))==text
    return p,q


def summary(rows):
    indexes=defaultdict(list)
    for i,r in enumerate(rows): indexes[r["title"]].append(i)
    sizes=np.array([len(idx) for idx in indexes.values()])
    pick=np.random.default_rng(SEED).integers(len(sizes),size=(10000,len(sizes)))
    def aggregate(x):
        return np.array([np.asarray(x)[ii].sum() for ii in indexes.values()])[pick].sum(1)
    values={}
    for mode in MODES:
        values[mode]={k:np.array([r[mode][k] for r in rows]) for k in ("exact","f1")}
        values[mode]["seconds"]=np.array([np.mean(r[mode]["times"]) for r in rows])
    arms={m:dict(exact=int(v["exact"].sum()),f1=float(v["f1"].mean()),seconds=float(v["seconds"].sum()),
                 median_ms=float(1000*np.median(v["seconds"]))) for m,v in values.items()}
    intervals={}
    for k in ("exact","f1"):
        delta=values["hybrid"][k].astype(float)-values["qwen"][k].astype(float)
        intervals[k]=dict(delta=float(delta.mean()),ci=np.quantile(aggregate(delta)/sizes[pick].sum(1),[.025,.975]).tolist())
    base,hybrid=(values[m]["seconds"] for m in ("qwen","hybrid"))
    intervals["speedup"]=dict(ratio=float(base.sum()/hybrid.sum()),ci=np.quantile(aggregate(base)/aggregate(hybrid),[.025,.975]).tolist())
    qualifying=(intervals["speedup"]["ci"][0]>1 and min(intervals[k]["ci"][0] for k in ("exact","f1"))>=-.03)
    selected=[r for r in rows if r["hybrid"]["route"]=="native"]
    def first(sign):
        return next((r["id"] for r in rows if (int(r["hybrid"]["exact"])-int(r["qwen"]["exact"]))==sign),None)
    return dict(questions=len(rows),articles=len(sizes),qwen_calls_avoided=len(selected),arms=arms,comparisons=intervals,
          qualified=bool(qualifying),first_exact_gain=first(1),first_exact_loss=first(-1),
          native_routed_exact=sum(r["native"]["exact"] for r in selected),qwen_on_native_routed_exact=sum(r["qwen"]["exact"] for r in selected))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen",type=Path,required=True)
    args=parser.parse_args()
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    data=corpus()
    calib,test=enroll(data)
    face=Face(FACES[0])
    reader=PageReader(args.qwen,"cuda",0.,face)
    OUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        confidences=[]
        for row in calib:
            paths=prepare(row,folder,data["pages"],face,reader.atlas)
            confidences.append(reader.answer(*paths,"native")["confidence"])
        reader.threshold=float(np.quantile(confidences,.75))
        files={r[3]:prepare(r,folder,data["pages"],face,reader.atlas) for r in test}
        pins=[RELEASE/"reader.safetensors",PARENT,Path("scripts/answer_page_with_fallback.py"),Path("scripts/read_page_questions.py"),
              Path(__file__),Path("references/visual_reader_fallback_protocol.md"),Path("RadialSpacesLearning/radial/bounded.py")]
        evidence=dict(threshold=reader.threshold,calibration=[r[3] for r in calib],confidence=confidences,
          sources=[dict(id=r[3],page=r[2],images=[digest(f) for f in files[r[3]]]) for r in test],
          bindings={p.name:digest(p) for p in pins},qwen=digest(args.qwen/"model.safetensors"))
        write(RESERVATION,evidence)
        reader.load_qwen()
        warm=prepare(calib[0],folder,data["pages"],face,reader.atlas)
        for arm in MODES: reader.answer(*warm,arm)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        outputs=[]
        for i,r in enumerate(test):
            row=dict(id=r[3],page=r[2],title=r[1],question=r[4],answers=r[6])
            for rep in range(2):
                offset=(i+rep)%3
                for arm in MODES[offset:]+MODES[:offset]:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    v=reader.answer(*files[r[3]],arm)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    if rep==0:
                        exact,f1=metrics(v["text"],r[6])
                        row[arm]=dict(**v,exact=exact,f1=f1,times=[])
                    else:
                        assert all(row[arm][k]==v[k] for k in v)
                    row[arm]["times"].append(elapsed)
            chosen=row[row["hybrid"]["route"]]
            assert all(chosen[k]==row["hybrid"][k] for k in ("text","stop","bounds"))
            outputs.append(row)
            if (i+1)%24==0: print("Scored",i+1,flush=True)
        write(OUT/"answers.json",outputs)
        result=summary(outputs)
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),
           reservation=digest(RESERVATION),outputs=digest(OUT/"answers.json"))
        write(OUT/"result.json",result)
        print(json.dumps(result),flush=True)


if __name__=="__main__": main()
