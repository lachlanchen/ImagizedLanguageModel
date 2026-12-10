"""Time the same photographed glyphs through single- and multiple-question reading."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np
import torch

from scripts.answer_optical_passage_qa import answer, load, PARENT, RELEASE
from scripts.evaluate_optical_passage_qa import metrics, save_page
from scripts.read_page_questions import PreparedPage, read_image, write_strip
from scripts.train_optical_passage_qa import corpus, Face, FACES, PUB

OUT = Path("references/evidence/visual_page_reuse")
PROTOCOL = Path("references/visual_page_reuse_protocol.md")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(net, encoder, page_path, questions, prepared):
    start = time.perf_counter()
    page = read_image(page_path, None)
    reader = PreparedPage(net, encoder, page) if prepared else None
    answers, costs = [], []
    last = start
    for path in questions:
        question = read_image(path, None)
        cells, bounds = reader.answer(question) if prepared else answer(net, encoder, page, question)
        png = io.BytesIO()
        png.name = "answer.png"
        write_strip(cells, png)
        current = time.perf_counter()
        costs.append(current-last)
        last = current
        answers.append((bounds, png.getvalue()))
    return answers, costs


def main():
    torch.set_num_threads(1)
    data = corpus()
    groups = {}
    for row in data["rows"]:
        if row[0] == "dev":
            groups.setdefault(row[2], {}).setdefault(row[4], row)
    selected = [(key, list(rows.values())[:3]) for key, rows in groups.items() if len(rows)>=3][:32]
    assert len(selected)==32
    face = Face(FACES[0])
    net, encoder = load()
    archive = {r["id"]:r for r in json.loads(gzip.decompress((PUB/"decisions.json.gz").read_bytes()))}
    observations = []
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        for i,(key, rows) in enumerate(selected):
            page_path = Path(tmp)/"page.png"
            save_page(data["pages"][key],page_path,face)
            paths = [Path(tmp)/f"q{j}.png" for j in range(3)]
            for path,row in zip(paths,rows): save_page(row[4],path,face)
            if i==0:
                run(net,encoder,page_path,paths,True)
                run(net,encoder,page_path,paths,False)
            reference=None
            timings={"single":[],"prepared":[]}
            for rep in range(5):
                for method in (("single","prepared") if (i+rep)%2==0 else ("prepared","single")):
                    results,seconds=run(net,encoder,page_path,paths,method=="prepared")
                    if reference is None: reference=results
                    if reference!=results: raise ValueError(f"Output changed on {key} using {method}")
                    timings[method].append(seconds)
            samples.append(dict(page=key,times=timings))
            for row,path,(bounds,output) in zip(rows,paths,reference):
                pred=data["pages"][key][slice(*bounds)]
                exact,f1=metrics(pred,row[6])
                old=archive[row[3]]
                assert list(bounds)==old["bounds"] and exact==old["exact"] and abs(f1-old["f1"])<1e-9
                observations.append(dict(id=row[3],page=key,question=row[4],answer=pred,source_answers=row[6],bounds=bounds,
                    exact=exact,f1=f1,page_png=digest(page_path.read_bytes()),question_png=digest(path.read_bytes()),answer_png=digest(output)))
    doc={}
    stats={}
    for method in ("single","prepared"):
        matrix=np.array([r["times"][method] for r in samples])
        doc[method]=np.median(matrix.sum(2),axis=1)
        stats[method]=dict(median_document_s=float(np.median(doc[method])),
            median_first_s=float(np.median(np.median(matrix[:,:,0],axis=1))),
            median_followup_s=float(np.median(np.median(matrix[:,:,1:],axis=1))))
    idx=np.random.default_rng(20261220).integers(32,size=(10000,32))
    ci=np.quantile(doc["single"][idx].sum(1)/doc["prepared"][idx].sum(1),[.025,.975]).tolist()
    result=dict(questions=len(observations),pages=len(samples),unchanged=len(observations),exact=sum(x["exact"] for x in observations),
        mean_f1=statistics.mean(x["f1"] for x in observations),speedup=float(doc["single"].sum()/doc["prepared"].sum()),
        speedup_ci=ci,stats=stats,protocol=digest(PROTOCOL.read_bytes()),torch_version=torch.__version__,
        weights={p.name:digest(p.read_bytes()) for p in (RELEASE/"reader.safetensors",PARENT)},threads=1)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,value in (("result",result),("questions",observations),("times",samples)):
        (OUT/(name+".json")).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__": main()
