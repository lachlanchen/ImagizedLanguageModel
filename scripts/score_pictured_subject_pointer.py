"""Take paired differences on fixed masked whole-reply judgments."""

import numpy as np
from scipy.stats import binomtest

from scripts.evaluate_pictured_subject_pointer import ARMS,EVIDENCE,WORK,NAME
from scripts.evaluate_visual_clause_split import check,digest,file_hash,load,write_json


def paired(a,b):
    d=np.asarray(a,dtype=int)-np.asarray(b,dtype=int)
    gain=int(np.sum(d==1))
    lost=int(np.sum(d==-1))
    if not len(d):
        return dict(n=0)
    rng=np.random.default_rng(8266)
    draws=d[rng.integers(len(d),size=(20000,len(d)))].mean(axis=1)
    return dict(n=len(d),both=sum(int(i and j) for i,j in zip(a,b)),gained=gain,lost=lost,
                neither=sum(int(not (i or j)) for i,j in zip(a,b)),net=gain-lost,
                difference=float(d.mean()),interval=np.quantile(draws,[.025,.975]).tolist(),
                discordant_exact_p=float(binomtest(gain,gain+lost).pvalue) if gain+lost else 1.0)


def main():
    dest=EVIDENCE/"assessment.json"
    if dest.exists():
        raise FileExistsError(dest)
    freeze=load(WORK/"prediction_freeze.json")
    for n in ("blind.json","ledger.json","panels.json"):
        check(WORK/n,freeze["files"][n])
    blind=load(WORK/"blind.json")
    ledger={r["case"]:r["arms"] for r in load(WORK/"ledger.json")}
    panels=load(WORK/"panels.json")
    fields=("grammatical_both","participants","facts")
    grades={}
    for i,parity in enumerate(("even","odd")):
        part=load(WORK/f"grade_{parity}.json")
        expected={(q["case"],k) for q in blind[i::2] for k in q["choices"]}
        assert len(part)==len(expected) and {(r["case"],r["id"]) for r in part}==expected
        for r in part:
            assert all(type(r[a]) is bool for a in fields) and r["note"].strip()
            grades[r["case"],r["id"]]=r
    audit={}
    for q in blind:
        case=q["case"]
        audit[case]={}
        for arm in ARMS:
            rec=ledger[case][arm]
            assert digest((NAME+"|"+case+"|"+rec["png"]).encode())[:24]==rec["id"]
            grade=grades[case,rec["id"]]
            assert not grade[fields[0]] or rec["sentences"]==2
            audit[case][arm]={f:grade[f] for f in fields}
            audit[case][arm]["complete"]=all(grade[f] for f in fields)
    counts={}
    changes={}
    for group in ("unselected","triggered"):
        keys=panels[group]
        counts[group]={arm:{f:sum(audit[k][arm][f] for k in keys) for f in (*fields,"complete")} for arm in ARMS}
        changes[group]={arm:paired([audit[k]["pointer"]["complete"] for k in keys],
                                   [audit[k][arm]["complete"] for k in keys]) for arm in ("literal","first")}
    criteria=dict(unselected_over_literal=changes["unselected"]["literal"]["net"]>=2,
                  triggered_over_literal=changes["triggered"]["literal"]["net"]>=4,
                  triggered_over_first=changes["triggered"]["first"]["net"]>=2)
    write_json(EVIDENCE/"masked_reviews.json",list(grades.values()))
    write_json(dest,dict(protocol=file_hash(EVIDENCE.parent.parent/"pictured_subject_pointer_protocol.md"),
               emissions=file_hash(EVIDENCE/"emissions.json"),reviews=file_hash(EVIDENCE/"masked_reviews.json"),
               masked=file_hash(WORK/"blind.json"),panels=counts,pairs=changes,overlap=panels["overlap"],
               unique_sources=len(blind),unique_outputs=len(grades),criteria=criteria,passed=all(criteria.values()),
               interval="Seeded paired source bootstrap, percentile 95%, 20,000 resamples within each panel; exact sign test on discordant cases.",
               readers="Two implementation collaborators acting as model-based readers. Masked choices; disjoint halves. No human adjudication."))


if __name__=="__main__":
    main()
