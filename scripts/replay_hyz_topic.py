"""Rebuild a held bone's registered topic classifier and read a supplied strip."""
import argparse
import json
from pathlib import Path

import torch

from ilm.hyz_factual_reader import Facts, features, PicturedFacts
from ilm.oracle_account_reader import Reader, VIEWS
from scripts.etym import oracle_account_data as data


ROOT = data.ROOT
PUBLIC = ROOT/"references/evidence/hyz_pictured_facts"
NATIVE = ROOT/"references/evidence/oracle_account_reading"


def held_model(piece, view):
    freeze = json.loads((PUBLIC/"freeze.json").read_bytes())
    folds = freeze["folds"]
    if piece not in folds:
        raise ValueError(f"Piece outside the frozen assessment {piece}")
    proj = ROOT/"references/evidence/schwartz_proposition/features.jsonl.gz"
    for path in (NATIVE/"freeze.json",proj):
        if data.hash_file(path)!=freeze["bindings"][str(path.relative_to(ROOT))]:
            raise ValueError("Changed release file")
    order = folds[piece]
    allowed = set(order)
    nativefile = NATIVE/"huadong.emissions.jsonl.gz"
    if data.hash_file(nativefile)!=json.loads((NATIVE/"freeze.json").read_bytes())["files"][nativefile.name]:
        raise ValueError("Changed source sign predictions")
    answers = {}
    for r in data.jsonlines(proj):
        key = f'{r["piece"]}/{r["group_index"]}'
        if key in allowed and r["features"].get("topic") is not None:
            answers[key] = r["features"]["topic"]
    docs = {r["id"]:features(r["views"][view]["methods"]["context"]["ids"],True)
            for r in data.jsonlines(nativefile) if r["id"] in answers}
    kept = [key for key in order if key in answers]
    model = Facts.fit([docs[k] for k in kept],[answers[k] for k in kept])
    return PicturedFacts(Reader.load(),{view:{"topic":model}})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--held-piece",required=True)
    p.add_argument("--view",choices=VIEWS,required=True)
    p.add_argument("--source",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    result=held_model(args.held_piece,args.view).answer(args.source.read_bytes(),args.view)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
