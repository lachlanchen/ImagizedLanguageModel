"""Recount free PNGs and test the same frozen writers with a familiar pictured request."""
from collections import Counter,defaultdict
from hashlib import sha256
from io import BytesIO
import gzip
import json
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
from scripts.author_evidenced_requests import OUT,WORK,MODELS,INTENTS
from scripts.evidenced_origin_data import NARROW,MISSING
from scripts.evaluate_evidenced_origin import INK,cases,programs,safe_forms
from scripts.train_dictionary_parts import write_json
from scripts.train_evidenced_origin import ARMS
from scripts.write_pictured_origin_prose import load
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import tile
from scripts.train_pictured_origin_prose import records


def main():
    dest=OUT/"audit.json"
    if dest.exists():raise FileExistsError(dest)
    torch.set_num_threads(2)
    score=json.loads((OUT/"score.json").read_text())
    assert sha(WORK/"outputs.zip")==score["images"]
    repeat=defaultdict(Counter);sample=defaultdict(list)
    with gzip.open(WORK/"answers.jsonl.gz","rt") as fp,ZipFile(WORK/"outputs.zip") as z:
        for line in fp:
            r=json.loads(line)
            if r["member"]:
                with Image.open(BytesIO(z.read(r["member"]))) as im:
                    y=(255-np.asarray(im.convert("L"))).reshape(32,-1,32).transpose(1,0,2)
            else:y=np.empty((0,32,32),np.uint8)
            assert sha256(y.tobytes()).hexdigest()==r["pixels"]
            assert np.array_equal(y,INK(r["actual"])) if len(y) else r["actual"]==""
            group="/".join(map(str,(r["arm"],r["panel"],r["lang"],r["kind"],r["variant"])))
            a,l,_,g=r["values"]
            if r["kind"]=="origin":
                good=r["actual"] in safe_forms(tuple(r["values"]))
            else:
                target={"term":a,"language":l,"gloss":g or MISSING}[r["kind"]]
                good=np.array_equal(y,INK(target))
            assert (good and r["stopped"])==bool(r["faithful"])
            repeat[group].update(n=1,faithful=int(good and r["stopped"]))
            if r["index"]<12 and r["variant"]=="real" and r["panel"]=="qualified" and r["kind"]=="origin":
                sample[r["arm"]+"/"+str(r["lang"])].append(dict(head=r["head"],actual=r["actual"],fields=r["values"]))
    for key,c in repeat.items():
        assert all(score["groups"][key][m]==v for m,v in c.items())
    # Each stable prompt is a first training wording, regardless of the panel language.
    base=[r for r in cases() if r["panel"]=="qualified" and r["lang"]==0 and r["variant"]=="real"]
    known=defaultdict(Counter)
    alphabet={tile(c).tobytes():c for c in sorted({c for r in records("train") for c in r["text"]})}
    for arm in ARMS:
        net=load(MODELS/(arm+".safetensors"))
        chars=[alphabet[y.tobytes()] for y in net.atlas.numpy()]
        for off in range(0,len(base),48):
            batch=[dict(r,question=NARROW[INTENTS.index(r["kind"])][0]) for r in base[off:off+48]]
            for r,path in zip(batch,programs(net,batch)):
                answer="".join(r["values"][r["order"][v-net.copy_start]] if v>=net.copy_start else chars[v-1] for v in path if v)
                exact=answer in safe_forms(r["values"]) if r["kind"]=="origin" else answer==r["reference"]
                stat=known[arm+"/"+r["kind"]]
                stat.update(n=1,faithful=int(exact and path[-1]==0))
    write_json(dest,dict(recount=dict(repeat),familiar=dict(known),sample=dict(sample)))
    print(dict(known))

if __name__=="__main__": main()
