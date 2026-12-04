"""Join the two frozen topic answers and measured serving costs per enrolled piece."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np

from scripts.etym import oracle_account_data as data


ROOT = data.ROOT
BASE = ROOT/"references/evidence"
QWEN = BASE/"hyz_topic_qwen"
NATIVE = BASE/"hyz_pictured_facts"
SCORES = BASE/"hyz_pictured_facts_assessment/scores.jsonl.gz"
PUBLIC = BASE/"hyz_topic_comparison"


def load(path):
    return json.loads(path.read_bytes())


def check(path,digest):
    if data.hash_file(path)!=digest: raise ValueError(f"File differs from release {path}")


def totals(rows):
    return dict(cases=len(rows),native_correct=sum(r["native_hit"] for r in rows),
                qwen_correct=sum(r["qwen_hit"] for r in rows),
                native_seconds=sum(r["native_seconds"] for r in rows),
                http_seconds=sum(r["http_seconds"] for r in rows))


def main(native_sha, qwen_sha, scores_sha):
    if (PUBLIC/"result.json").exists(): raise FileExistsError(PUBLIC/"result.json")
    pins = [(NATIVE/"freeze.json",native_sha),(QWEN/"freeze.json",qwen_sha),(SCORES,scores_sha)]
    for path,pin in pins: check(path,pin)
    for folder in (NATIVE,QWEN):
        seal = load(folder/"freeze.json")
        for name,pin in seal["files"].items(): check(folder/name,pin)
        for name,pin in seal["bindings"].items(): check(ROOT/name,pin)
    scores={r["id"]:r for r in data.jsonlines(SCORES)}
    native={r["id"]:r for r in data.jsonlines(NATIVE/"outputs.jsonl.gz")}
    times={r["id"]:r["seconds"] for r in load(NATIVE/"cost.json")["cases"] if r["view"]=="rubbing"}
    qtime={r["id"]:r["http_seconds"] for r in load(QWEN/"cost.json")["cases"]}
    reserved=load(QWEN/"reservation.json")
    replies=load(QWEN/"responses.json")["cases"]
    joined=[]
    with ZipFile(QWEN/"raw.zip") as wires:
        for slot,reply in zip(reserved["cases"],replies,strict=True):
            key=slot["reader_id"]
            pred=native[key]["views"]["rubbing"]["context"]["topic"]
            grade=scores[key]
            source=slot["source"]
            if not (source==grade["sources"]["rubbing"]==native[key]["sources"]["rubbing"]==reply["source"] and
                    slot["id"]==reply["id"] and grade["views"]["rubbing"]["context"]["topic"]==pred):
                raise ValueError("Source or native answer mismatch")
            raw=wires.read(reply["utf8_member"])
            if sha256(raw).hexdigest()!=reply["utf8_sha256"]: raise ValueError("Changed answer")
            code=raw.decode().strip()
            chosen=code if reply["stop"]=="eos" and code in reserved["codes"] else None
            if chosen!=reply["predicted"]: raise ValueError("Reranking changed reply")
            truth=grade["gold"]["topic"]
            if truth not in reserved["codes"]: raise ValueError("Unqualified target")
            joined.append(dict(id=key,account=slot["account"],piece=slot["piece"],source=source,gold=truth,
                               native=pred,qwen=chosen,stop=reply["stop"],qwen_text=raw.decode(),native_hit=pred==truth,
                               qwen_hit=chosen==truth,native_seconds=times[key],http_seconds=qtime[slot["id"]]))
    if len({r["piece"] for r in joined})!=len(joined) or len(joined)!=45: raise ValueError("Unexpected panel")
    delta=np.array([int(r["native_hit"])-int(r["qwen_hit"]) for r in joined])
    draws=np.random.default_rng(20261205).choice(delta,(10000,len(delta)),replace=True).mean(1)
    result=dict(all=totals(joined),after_first=totals(joined[1:]),net_pp=100*float(delta.mean()),
                interval_pp=(100*np.percentile(draws,[2.5,97.5])).tolist(),native_only=int((delta==1).sum()),
                qwen_only=int((delta==-1).sum()),both=sum(r["native_hit"] and r["qwen_hit"] for r in joined),
                qwen_choices=dict(Counter(r["qwen"] or "unavailable" for r in joined)),
                native_choices=dict(Counter(r["native"] for r in joined)),
                bindings={str(p.relative_to(ROOT)):h for p,h in pins})
    PUBLIC.mkdir(exist_ok=True)
    data.write_rows(PUBLIC/"cases.jsonl.gz",joined)
    result["files"]={"cases.jsonl.gz":data.hash_file(PUBLIC/"cases.jsonl.gz")}
    (PUBLIC/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("native","qwen","scores"):
        p.add_argument("--"+x+"-sha",required=True)
    a=p.parse_args()
    main(a.native_sha,a.qwen_sha,a.scores_sha)
