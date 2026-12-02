"""Score free pictured revisions with a masked reviewer for each disjoint source half."""
from scripts.evaluate_visual_clause_boundary import ARMS,EVIDENCE,WORK,NAME
from scripts.evaluate_visual_clause_split import check,digest,file_hash,load,write_json
from scripts.score_pictured_subject_pointer import paired


def main():
    dest=EVIDENCE/"assessment.json"
    if dest.exists():
        raise FileExistsError(dest)
    freeze=load(WORK/"prediction_freeze.json")
    for name in ("ledger.json","panels.json","blind.json"):
        check(WORK/name,freeze["files"][name])
    blind=load(WORK/"blind.json")
    ledger={r["case"]:r["arms"] for r in load(WORK/"ledger.json")}
    panel=load(WORK/"panels.json")
    axes=("grammatical_both","participants","facts")
    reads={}
    for i,label in enumerate(("even","odd")):
        rows=load(WORK/f"grade_{label}.json")
        expected={(r["case"],key) for r in blind[i::2] for key in r["choices"]}
        assert len(rows)==len(expected) and {(r["case"],r["id"]) for r in rows}==expected
        for row in rows:
            assert row["note"].strip() and all(type(row[f]) is bool for f in axes)
            reads[row["case"],row["id"]]=row
    outcomes={}
    for q in blind:
        key=q["case"]
        outcomes[key]={}
        for arm in ARMS:
            rec=ledger[key][arm]
            assert rec["id"]==digest((NAME+"|"+key+"|"+rec["png"]).encode())[:24]
            judgment=reads[key,rec["id"]]
            assert not judgment["grammatical_both"] or rec["sentences"]==2
            outcomes[key][arm]={f:judgment[f] for f in axes}
            outcomes[key][arm]["complete"]=all(judgment[f] for f in axes)
    counts={}
    contrasts={}
    for label in ("unselected","disagreement"):
        keys=panel[label]
        counts[label]={arm:{f:sum(outcomes[k][arm][f] for k in keys) for f in (*axes,"complete")} for arm in ARMS}
        contrasts[label]={arm:paired([outcomes[k]["learned"]["complete"] for k in keys],
                                     [outcomes[k][arm]["complete"] for k in keys]) for arm in ("literal","position")}
    u=contrasts["unselected"]
    d=contrasts["disagreement"]
    criteria=dict(unselected_vs_literal=u["literal"].get("net",0)>=2,
                  disagreement_vs_literal=d["literal"].get("net",0)>=4,unselected_vs_position=u["position"].get("net",0)>0)
    write_json(EVIDENCE/"masked_reviews.json",list(reads.values()))
    write_json(dest,dict(emissions=file_hash(EVIDENCE/"emissions.json"),reviews=file_hash(EVIDENCE/"masked_reviews.json"),
                         distinct_sources=len(blind),distinct_answers=len(reads),panels=counts,paired=contrasts,
                         overlap=panel["overlap"],criteria=criteria,qualified=all(criteria.values()),
                         review="Separate halves, model-based implementation collaborators, arm-masked, one choice per distinct answer on each source."))
if __name__=="__main__":
    main()
