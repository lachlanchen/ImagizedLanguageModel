"""Fit and freeze piece-excluded factual answers from the paired source records."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from ilm.hyz_factual_reader import QUESTIONS, PicturedFacts, all_predictions, build_banks
from ilm.oracle_account_reader import Reader,VIEWS
from scripts.etym import oracle_account_data as data


ROOT = data.ROOT
PUBLIC = ROOT/"references/evidence/hyz_pictured_facts"
MODEL = ROOT/"models/hyz_factual_reader"
SIGN = ROOT/"references/evidence/oracle_account_reading"
CODES = ROOT/"references/evidence/schwartz_proposition/features.jsonl.gz"
RESERVE = ROOT/"references/evidence/hyz_topic_qwen/reservation.json"
SIGN_MODEL = ROOT/"models/oracle_account_reader/fit.json"


def training_projection(eligible_ids):
    # Only this fold's training rows can supply possible answers or features.
    return {r["account"]:{k:v for k,v in r["features"].items() if k in QUESTIONS}
            for r in data.jsonlines(CODES) if r["account"] in eligible_ids}


def training_rows(inventory, ids):
    projection = training_projection({r["account"] for r in inventory if r["id"] in ids})
    return [dict(r,answers=projection[r["account"]]) for r in inventory if r["id"] in ids]


def run(sign_seal, codes_sha, reserve_sha):
    if (PUBLIC/"freeze.json").exists() or MODEL.exists():
        raise FileExistsError("A completed release exists")
    for path,pin in [(SIGN/"freeze.json",sign_seal),(CODES,codes_sha),(RESERVE,reserve_sha)]:
        if data.hash_file(path)!=pin:
            raise ValueError("Changed receipt "+str(path))
    freeze = json.loads((SIGN/"freeze.json").read_bytes())
    for name,expected in freeze["files"].items():
        if data.hash_file(SIGN/name)!=expected: raise ValueError("Changed emissions")
    torch.set_num_threads(1)
    tick = time.perf_counter()
    optical_reader = Reader.load()
    restore_seconds = time.perf_counter()-tick
    opt = {r["id"]:r for r in data.jsonlines(SIGN/"huadong.emissions.jsonl.gz")}
    sources = {r["id"]:r for r in data.roster("huadong")}
    inventory = []
    for record in data.jsonlines(CODES):
        # Metadata only. Gold fields are projected separately for each training fold.
        piece, group = record["piece"],record["group_index"]
        key = f"{piece}/{group}"
        source = sources[key]
        signs = {}
        for view in VIEWS:
            archived = opt[key]["views"][view]
            if archived["source"] != source["sources"][view]:
                raise ValueError("Source address mismatch")
            signs[view] = {m:archived["methods"][arm]["ids"] for m,arm in
                           (("context","context"),("bag","optical"))}
        inventory.append(dict(id=key,account=record["account"],piece=piece,tier=record["tier"],
                              group=group,sources=source["sources"],signs=signs))
    inventory.sort(key=lambda r:(int(r["piece"][2:]),r["group"]))
    assert len({r["id"] for r in inventory}) == len(inventory) == 95
    outputs, costs, folds = [], [], {}
    for piece in dict.fromkeys(r["piece"] for r in inventory):
        held = [r for r in inventory if r["piece"]==piece]
        blocked = {v:{r["sources"][v] for r in held if any(c[v] for c in sources[r["id"]]["cells"])} for v in VIEWS}
        ids = [r["id"] for r in inventory if r["piece"]!=piece and all(r["sources"][v] not in blocked[v] for v in VIEWS)]
        folds[piece] = ids
        train = training_rows(inventory,set(ids))
        banks = {v:build_banks(train,v) for v in VIEWS}
        topic = PicturedFacts(optical_reader,{v:{"topic":banks[v]["topic"]["context"]} for v in VIEWS})
        for r in held:
            views = {v:all_predictions(r["signs"][v],train,banks[v],v) for v in VIEWS}
            for v in VIEWS:
                raw = data.strip(sources[r["id"]],v)
                t = time.perf_counter()
                result = topic.answer(raw,v,"topic")
                seconds = time.perf_counter()-t
                if result["source_sha256"]!=r["sources"][v] or result["answer"]!=views[v]["context"]["topic"] or result["sign_ids"]!=r["signs"][v]["context"]:
                    raise ValueError("Fold deployment disagrees with source release")
                costs.append(dict(id=r["id"],view=v,seconds=seconds))
            outputs.append(dict(id=r["id"],account=r["account"],piece=piece,tier=r["tier"],sources=r["sources"],views=views,fold=piece))
    PUBLIC.mkdir(exist_ok=True,parents=True)
    data.write_rows(PUBLIC/"outputs.jsonl.gz",outputs)
    (PUBLIC/"cost.json").write_text(json.dumps(dict(sign_restore_seconds=restore_seconds,cases=costs),indent=2)+"\n")
    paths = [SIGN/"freeze.json",CODES,RESERVE,SIGN_MODEL,ROOT/"references/hyz_pictured_facts_protocol.md",
             ROOT/"references/evidence/schwartz_proposition/topic.sources.json",
             ROOT/"references/evidence/hyz_accounts/reader_replay.json",ROOT/"ilm/hyz_factual_reader.py",
             ROOT/"scripts/read_hyz_fact.py",Path(__file__).resolve()]
    receipt = dict(folds=folds,files={n:data.hash_file(PUBLIC/n) for n in ("outputs.jsonl.gz","cost.json")},
                   bindings={str(p.relative_to(ROOT)):data.hash_file(p) for p in paths})
    (PUBLIC/"freeze.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(data.hash_file(PUBLIC/"freeze.json"),flush=True)
    train = training_rows(inventory,{r["id"] for r in inventory})
    banks = {v:{f:ms["context"].serialize() for f,ms in build_banks(train,v).items()} for v in VIEWS}
    MODEL.mkdir()
    (MODEL/"facts.json.gz").write_bytes(gzip.compress(json.dumps(banks,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
    (MODEL/"fit.json").write_text(json.dumps(dict(accounts=len(train),pieces=len(folds),sign_model_sha256=data.hash_file(SIGN_MODEL),
                       fold_freeze_sha256=data.hash_file(PUBLIC/"freeze.json"),files={"facts.json.gz":data.hash_file(MODEL/"facts.json.gz")}),indent=2)+"\n")
    restored = PicturedFacts.load()
    first = inventory[0]
    for v in VIEWS:
        answer = restored.answer(data.strip(sources[first["id"]],v),v)
        assert answer["sign_ids"] == first["signs"][v]["context"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha",required=True)
    p.add_argument("--codes-sha",required=True)
    p.add_argument("--reservation-sha",required=True)
    a=p.parse_args()
    run(a.native_sha,a.codes_sha,a.reservation_sha)
