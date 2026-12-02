"""Compare where each writer actually ended its first pictured sentence."""
from zipfile import ZipFile

from scripts.evaluate_visual_clause_boundary import WORK,EVIDENCE
from scripts.evaluate_visual_clause_split import digest,file_hash,groups_from_png,load,write_json
from scripts.figure_book_order_prior import Plate,PAPER
from scripts.figure_pictured_subject import place
from scripts.figure_shared_stage_reader import frame_chart
from scripts.figure_visual_clause_split import excerpt
from scripts.fit_grounded_optical_rewrite import member


def main():
    assess=load(EVIDENCE/"assessment.json")
    panel=load(WORK/"panels.json")
    votes={r["id"]:all(r[a] for a in ("grammatical_both","participants","facts")) for r in load(EVIDENCE/"masked_reviews.json")}
    led={r["case"]:r["arms"] for r in load(WORK/"ledger.json")}
    ins={r["case"]:r for r in load(WORK/"inputs.json")}
    rank=panel["disagreement"]
    diff={k:int(votes[led[k]["learned"]["id"]])-int(votes[led[k]["literal"]["id"]]) for k in rank}
    picks=[]
    for sign in (1,-1):
        pick=next((k for k in rank if diff[k]==sign),None)
        if pick:
            picks.append(pick)
    for k in rank:
        if len(picks)==2:
            break
        if k not in picks: picks.append(k)
    assert len(picks)==2
    plate=Plate("Where_a_pictured_sentence_breaks",268)
    full=PAPER/"evidence/visual_boundary_reviewed_pages.zip"
    short=PAPER/"evidence/visual_boundary_figure_ink.zip"
    details=[]
    with ZipFile(WORK/"inputs.zip") as given, ZipFile(WORK/"emissions.zip") as outputs, ZipFile(full,"w") as public, ZipFile(short,"w") as strips:
        for k in sorted(set(panel["unselected"]+panel["disagreement"])):
            row=ins[k]
            source=given.read(row["member"])
            assert digest(source)==row["png"]
            member(public,row["member"],source)
            for row in led[k].values():
                ans=outputs.read(row["member"])
                assert digest(ans)==row["png"]
                member(public,row["member"],ans)
        for j,k in enumerate(picks):
            top=j*76
            label={1:"The new split preserves a previously lost meaning",-1:"The new split loses a previously complete meaning",0:"Different splits with the same complete-meaning score"}[diff[k]]
            plate.text(0,top,"ab"[j]+"   "+label,11,True)
            for g,x,lab in ((0,90,"End of first sentence"),(1,290,"Start of second sentence")):
                plate.text(x,top+15,lab,8,True,"235970")
                for i,arm in enumerate(("literal","learned")):
                    row=led[k][arm]
                    raw=outputs.read(row["member"])
                    groups=groups_from_png(raw)
                    assert len(groups)==2
                    start,end=(max(0,len(groups[0])-5),len(groups[0])) if g==0 else (0,min(5,len(groups[1])))
                    data=excerpt(raw,g,start,end)
                    name=f"{k}/{arm}-{g}.png"
                    y=top+29+i*18
                    if g==0: plate.text(0,y+1,("Local edit","Whole source")[i],8.4)
                    place(plate,strips,name,data,x,y,185,.61)
                    details.append(dict(member=row["member"],png=row["png"],group=g,start=start,end=end,excerpt=name))
        plate.text(0,156,"c   Complete revisions on the two held panels",11,True)
        arms=("literal","position","learned")
        series={label:[assess["panels"][key][a]["complete"] for a in arms] for key,label in
                      (("unselected","First 32"),("disagreement","Differing 32"))}
        frame_chart(plate,["Local edit ranking","Position prior","Whole-source network"],series,top=171,scale=9,axis_max=32)
    plate.finish()
    write_json(EVIDENCE/"figure.json",dict(file=plate.name,items=plate.sources,picks=picks,
               differences=[diff[k] for k in picks],series=series,details=details,study=file_hash(EVIDENCE/"assessment.json"),
               archive=file_hash(full),strips=file_hash(short)))


if __name__=="__main__":
    main()
