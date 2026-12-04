"""Describe the day strings and role-specific constituents available in each old fold."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
ASSESSMENT=ROOT/"references/evidence/hyz_pictured_facts_assessment/scores.jsonl.gz"
FOLDS=ROOT/"references/evidence/hyz_pictured_facts/freeze.json"
PUBLIC=ROOT/"references/evidence/hyz_calendar_development"


def calendar():
    stems="jia yi bing ding wu ji geng xin ren gui".split()
    branches="zi chou yin mao chen si wu wei shen you xu hai".split()
    forms={stem:(stem,) for stem in stems}
    for i in range(60):
        stem,branch=stems[i%10],branches[i%12]
        forms[stem+branch]=(stem,branch)
    if len(forms)!=70: raise ValueError("Ambiguous calendar codes")
    return forms


def main():
    pins={ASSESSMENT:"9472ab3fb96a74e5372f31fc65e0dc19be704048a73e87254ab8b2f166aa7cae",
          FOLDS:"573b6ee6b6b34f30f0fe4a633651c27bd80b8802848f92f311cbb3f1d6ddd177"}
    for path,digest in pins.items():
        if sha256(path.read_bytes()).hexdigest()!=digest: raise ValueError("Source differs from release")
    with gzip.open(ASSESSMENT,"rt") as stream:
        rows={row["id"]:row for row in map(json.loads,stream)}
    folds=json.loads(FOLDS.read_bytes())["folds"]
    forms=calendar()
    ledger=[]
    for key,row in rows.items():
        target=row["gold"]["divination_day"]
        if target is None: continue
        train={k:rows[k]["gold"]["divination_day"] for k in folds[row["piece"]] if rows[k]["gold"]["divination_day"]}
        whole=[k for k,value in train.items() if value==target]
        if bool(whole)!=row["seen"]["divination_day"]: raise ValueError("Fold support mismatch")
        witnesses=[[k for k,value in train.items() if len(forms[value])>j and forms[value][j]==unit]
                   for j,unit in enumerate(forms[target])]
        ledger.append(dict(id=key,target=target,units=forms[target],whole_witnesses=whole,
                           component_witnesses=witnesses,constituents_seen=all(witnesses)))
    counts=Counter("whole" if r["whole_witnesses"] else "constituents_only" if r["constituents_seen"]
                   else "missing_constituent" for r in ledger)
    result=dict(role="divination_day",scope="post-assessment support census in the original 95 accounts",n=len(ledger),
                counts=dict(counts),rows=ledger,bindings={str(p.relative_to(ROOT)):d for p,d in pins.items()})
    PUBLIC.mkdir(exist_ok=True)
    path=PUBLIC/"support.json"
    raw=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    if path.exists() and path.read_bytes()!=raw: raise ValueError("Existing result differs")
    path.write_bytes(raw)
    print(dict(counts),sha256(raw).hexdigest())


if __name__=="__main__":
    main()
