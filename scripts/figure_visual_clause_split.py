"""Place original sentence-boundary ink alongside the held grammatical and meaning counts."""
from io import BytesIO
from zipfile import ZipFile

from PIL import Image
from pptx.util import Pt
from reportlab.lib.utils import ImageReader
from ilm.visual_lm.natural_reason import picture
from scripts.evaluate_visual_clause_split import (
    EVIDENCE, WORK, as_png, digest, file_hash, groups_from_png, load, write_json,
)
from scripts.figure_book_order_prior import PAPER, Plate
from scripts.figure_natural_reasons import tighten
from scripts.figure_shared_stage_reader import frame_chart
from scripts.fit_grounded_optical_rewrite import member


def excerpt(raw, group, begin, end):
    words = groups_from_png(raw)[group]
    return tighten(as_png(picture(words[begin:end])))


def main():
    assess = load(EVIDENCE / "assessment.json")
    grades = {r["id"]:r for r in load(EVIDENCE / "masked_reviews.json")}
    ledger = {r["case"]:r for r in load(WORK / "ledger.json")}
    sample = load(WORK / "panels.json")["unselected"]
    reviewed = {k:grades[ledger[k]["arms"]["referent"]["id"]] for k in sample}
    good = next(k for k,r in reviewed.items() if all(r[a] for a in assess["rubric"]))
    loss = next(k for k,r in reviewed.items() if not r["participants"])
    shown = []
    plate = Plate("Writing_a_second_sentence", 250)
    evidence = PAPER / "evidence"
    raw_files = evidence / "clause_split_reviewed_pages.zip"
    snippets = evidence / "clause_split_figure_strips.zip"
    inputs = {r["case"]:r for r in load(WORK / "inputs.json")}
    with ZipFile(WORK / "emissions.zip") as original, ZipFile(WORK / "inputs.zip") as given, ZipFile(raw_files, "w") as public, ZipFile(snippets,"w") as strips:
        for k in sample:
            member(public, inputs[k]["member"], given.read(inputs[k]["member"]))
            for arm in ledger[k]["arms"].values():
                raw = original.read(arm["member"])
                assert digest(raw) == arm["png"]
                member(public, arm["member"], raw)
        for j,(k,title) in enumerate(((good,"A street through time"),(loss,"A college acquires a human pronoun"))):
            row = ledger[k]["arms"]["referent"]
            raw = original.read(row["member"])
            groups = groups_from_png(raw)
            y = 61*j
            plate.text(0, y, "ab"[j] + "   " + title, 11, True)
            for group, (start,end,label) in enumerate(((max(0,len(groups[0])-6),len(groups[0]),"Sentence 1 ends"),
                                                      (0,min(9,len(groups[1])),"Sentence 2 begins"))):
                blob = excerpt(raw,group,start,end)
                name = k + f"/strip-{group}.png"
                member(strips,name,blob)
                plate.sources.append(dict(archive=snippets.name, member=name, sha256=digest(blob)))
                shown.append(dict(full=row["member"], raw=row["png"], group=group, begin=start,end=end,excerpt=name))
                yy=y+17+group*19
                plate.text(0,yy+2,label,8.6)
                with Image.open(BytesIO(blob)) as im:
                    w,h=im.size
                scale=min(350/w,0.72)
                w,h=w*scale,h*scale
                plate.pdf.drawImage(ImageReader(BytesIO(blob)),105,plate.height-yy-h,w,h)
                plate.slide.shapes.add_picture(BytesIO(blob), Pt(105), Pt(yy),Pt(w),Pt(h))
    plate.text(0,125,"c   Revising 24 previously unseen sentences",11,True)
    order=("copy","comma","literal","referent")
    series={label:[assess["panels"]["unselected"][a][field] for a in order]
            for label,field in (("Grammatical","grammatical_both"),("Complete","complete"))}
    frame_chart(plate,["Unchanged image","Midpoint comma","Learned literals","Literals + source address"],series,
                top=142,scale=13,axis_max=24)
    plate.finish()
    write_json(EVIDENCE / "figure.json",dict(file=plate.name,items=plate.sources,shown=shown,series=series,
                assessment=file_hash(EVIDENCE / "assessment.json"),picks=[good,loss],
                raw=file_hash(raw_files),strips=file_hash(snippets)))


if __name__ == "__main__":
    main()
