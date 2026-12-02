"""Render the actual second-clause openings and one transported historical word."""
from io import BytesIO
from zipfile import ZipFile

from PIL import Image
from pptx.util import Pt
from reportlab.lib.utils import ImageReader
from ilm.visual_lm.natural_reason import picture
from scripts.evaluate_pictured_subject_pointer import EVIDENCE,WORK
from scripts.evaluate_visual_clause_split import as_png,digest,file_hash,groups_from_png,load,write_json
from scripts.figure_book_order_prior import PAPER,Plate
from scripts.figure_shared_stage_reader import frame_chart
from scripts.figure_visual_clause_split import excerpt
from scripts.fit_grounded_optical_rewrite import member


def place(plate, archive, name, data, x, y, limit, scale):
    member(archive,name,data)
    with Image.open(BytesIO(data)) as im:
        w,h=im.size
    scale=min(limit/w,scale)
    w,h=w*scale,h*scale
    plate.pdf.drawImage(ImageReader(BytesIO(data)),x,plate.height-y-h,w,h)
    plate.slide.shapes.add_picture(BytesIO(data),Pt(x),Pt(y),Pt(w),Pt(h))
    plate.sources.append(dict(archive=archive.filename.rsplit("/",1)[-1],member=name,sha256=digest(data)))


def main():
    panel=load(WORK/"panels.json")
    cases=sorted(set(panel["unselected"]+panel["triggered"]))
    ledger={r["case"]:r["arms"] for r in load(WORK/"ledger.json")}
    inputs={r["case"]:r for r in load(WORK/"inputs.json")}
    grade={g["id"]:all(g[f] for f in ("grammatical_both","participants","facts")) for g in load(EVIDENCE/"masked_reviews.json")}
    changed=[k for k in panel["triggered"] if ledger[k]["literal"]["png"]!=ledger[k]["pointer"]["png"]]
    good=next(k for k in changed if grade[ledger[k]["pointer"]["id"]])
    loss=next(k for k in changed if grade[ledger[k]["literal"]["id"]] and not grade[ledger[k]["pointer"]["id"]])
    assess=load(EVIDENCE/"assessment.json")
    hist=load(EVIDENCE/"historical.json")
    picks=[good,loss]
    proof=next(r for r in hist["rows"] if r["arms"]["pointer"]["exact"] and r["arms"]["pointer"]["copies"]>=2)
    out=PAPER/"evidence"
    full=out/"pictured_subject_reviewed_pages.zip"
    excerpts=out/"pictured_subject_figure_strips.zip"
    plate=Plate("Choosing_the_subject_of_a_sentence",287)
    examples=[]
    with ZipFile(WORK/"inputs.zip") as given, ZipFile(WORK/"emissions.zip") as emitted, ZipFile(full,"w") as public, ZipFile(excerpts,"w") as strips:
        for k in cases:
            r=inputs[k]
            src=given.read(r["member"])
            assert digest(src)==r["png"]
            member(public,r["member"],src)
            for arm in ledger[k].values():
                raw=emitted.read(arm["member"])
                assert digest(raw)==arm["png"]
                member(public,arm["member"],raw)
        for j,k in enumerate(picks):
            y=61*j
            plate.text(0,y,("a   A named participant is retained","b   The selected place acquires the wrong role")[j],11,True)
            for i,arm in enumerate(("literal","pointer")):
                row=ledger[k][arm]
                raw=emitted.read(row["member"])
                n=min(10,len(groups_from_png(raw)[1]))
                crop=excerpt(raw,1,0,n)
                name=f"{k}/{arm}-opening.png"
                yy=y+16+i*20
                plate.text(0,yy+2,("Literal writer","Learned pointer")[i],8.4)
                place(plate,strips,name,crop,98,yy,367,.72)
                examples.append(dict(full=row["member"],sha256=row["png"],group=1,begin=0,end=n,excerpt=name))
        order=["literal","first","pointer"]
        series={label:[assess["panels"][g][arm]["complete"] for arm in order] for g,label in
                (("unselected","First 32"),("triggered","Triggered 32"))}
        plate.text(0,126,"c   Complete two-sentence replies",11,True)
        frame_chart(plate,["Literal writer","First two source words","Learned pointer"],series,top=140,scale=12,axis_max=24)
        plate.text(0,225,"d   Native ink copied into a second sentence",11,True)
        with ZipFile(WORK/"historical.zip") as buff:
            k=proof["case"]
            src=buff.read(k+"/source.png")
            raw=buff.read(k+"/pointer.png")
            assert digest(raw)==proof["arms"]["pointer"]["png"]
            ink=groups_from_png(src)[0][proof["offset"]]
            assert digest(ink)==hist["oracle_word"]
            index=groups_from_png(raw)[1].index(ink)
            for x,word,label in ((0,ink,"Source name"),(144,groups_from_png(raw)[1][index],"Output name")):
                plate.text(x,248,label,8.4)
                place(plate,strips,("source" if x==0 else "reply")+"-oracle.png",as_png(picture([word])),x+64,239,57,.8)
            plate.text(290,247,"5 / 16 exact renamed replies",9,True)
            plate.text(290,263,"Preselected unfamiliar-name trials",8)
    plate.finish()
    write_json(EVIDENCE/"figure.json",dict(file=plate.name,items=plate.sources,picks=picks,examples=examples,series=series,
               oracle=dict(case=k,index=index,word=hist["oracle_word"],source_offset=proof["offset"],ids=hist["ids"],out_hash=digest(raw)),
               research=file_hash(EVIDENCE/"assessment.json"),historical=file_hash(EVIDENCE/"historical.json"),
               public=file_hash(full),strips=file_hash(excerpts)))


if __name__=="__main__":
    main()
