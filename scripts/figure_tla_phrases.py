"""Verify and place complete native phrase translations beside editorial German."""

from argparse import ArgumentParser
import gzip
import json
from zipfile import ZipFile

from scripts.etym.tla_translation_data import render_png
from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
WRITER = EVIDENCE / "tla_phrase_translation"
ASSESS = EVIDENCE / "tla_phrase_assessment"
TITLE = ROOT / "models/tla_phrase_writer/examples/title"
NAME = "Composing_German_phrases_from_Egyptian_lines"
RECEIPT = EV / "tla_phrase_figure.json"


def material():
    result = read(ASSESS / "result.json")
    exact = read(ASSESS / "exact.json")
    require(exact["native"] == file_hash(WRITER / "freeze.json"), "Native freeze differs")
    for name, digest in result["files"].items():
        require(file_hash(ASSESS / name) == digest, "Changed assessment file: " + name)
    table = [["Complete translations", "Context", "Ink only", "Nearest", "Exchange", "Cue relay"]]
    arms = ("context", "ink", "nearest", "exchanged", "relay")
    for split, title in (("dev","Development (24)"),("test","Test (24)")):
        first = result["reviewers"]["primary"][split]["arms"]
        second = result["reviewers"]["secondary"][split]["arms"]
        table.append([title, *[f"{first[a]['stopped_whole']} / {second[a]['stopped_whole']}" for a in arms]])
    record = dict(file=NAME,score=file_hash(ASSESS/"result.json"),exact=file_hash(ASSESS/"exact.json"),
                  freeze=exact["native"],archive=result["files"]["specimens.zip"],details=[],specimens={},
                  table=table,layout=dict(width=656,height=470,labels=[],
                  table=dict(x=4,y=25,height=65,columns=[174,88,83,90,111,102],size=14)),
                  notes="Complete original native source and answer strips. Rows show independent model "
                        "readers A / B. Editorial reference wording is rendered in the native edition tiles. "
                        "TLA, BBAW and SAW, CC BY-SA 4.0.")
    label(record, "a   Whole meaning in two masked readings", 4, 0, True)
    selected=read(ASSESS/"specimens.json")
    with gzip.open(ASSESS/"dev.scores.jsonl.gz","rt") as lines:
        matches=[r for r in map(json.loads,lines) if r["arms"]["context"]["exact"]]
        require(len(matches)==1 and not matches[0]["panel"], "Unexpected exact development matches")
        dev=matches[0]
    require(dev["arms"]["context"]["png"]==dev["arms"]["ink"]["png"] and not dev["stored_target"],
            "Exact output or training overlap differs")
    blobs=[]
    with ZipFile(WRITER/"pixels.zip") as train_surface:
        label(record, "b   The sole exact composition • outside the meaning panel", 4, 104, True)
        for role, title, x, width, scale in (("source","Egyptian",4,None,.49),
                                             ("context","Both phrase replies and the edition",243,26,.48)):
            original=(TITLE/(role+".png")).read_bytes()
            digest=dev["source"] if role=="source" else dev["arms"][role]["png"]
            require(sha(original)==digest and original==train_surface.read(digest+".png"),"CLI title differs")
            if role=="context":
                require(render_png(dev["references"][0]["text"])==original,"Title edition differs")
            label(record,title,x,130)
            add_image(record,blobs,dev["id"],digest+".png",original,x,151,scale,width)
        record["specimens"]["title"]=dict(id=dev["id"],reference=dev["references"],panel=dev["panel"])
    # The first loss and gain use different comparators. Select each by its scored transition.
    with ZipFile(ASSESS/"specimens.zip") as specimens:
        for split, key, title, top, fields in (
            ("dev","loss_vs_nearest","c   First loss to intact retrieval • development",207,(
                ("source","Egyptian",4,234,4,254,.50,None),
                ("context","Composed reply",155,234,155,254,.48,None),
                ("nearest","Intact retrieval",337,234,337,254,.49,None),
                ("reference","Editorial German",4,281,155,280,.49,None))),
            ("test","gain_vs_exchanged","d   First gain over the exchanged source • test",315,(
                ("source","Egyptian",4,341,4,361,.54,None),
                ("context","Contextual reply • intact retrieval",243,341,243,361,.48,26),
                ("exchanged","Exchanged reply",4,402,4,422,.54,None),
                ("reference","Editorial German",243,402,243,422,.48,26))),
        ):
            case=selected[split][key]
            require(selected[split]["gain_vs_ink"] is None and selected[split]["loss_vs_ink"] is None,
                    "Context and ink differed on whole meaning")
            label(record,title,4,top,True)
            prefix="" if split=="dev" else "test_"
            with ZipFile(WRITER/(prefix+"pixels.zip")) as native:
                for role, caption, lx, ly, x, y, scale, wrap in fields:
                    if role=="reference":
                        original=render_png(case["references"][0]["text"])
                        member=case["id"]+"/editorial.png"
                    else:
                        member=case["members"][role]
                        original=specimens.read(member)
                        digest=case["source"] if role=="source" else case["arms"][role]["output"]["png"]
                        require(sha(original)==digest and original==native.read(digest+".png"),
                                "Scored original differs")
                    label(record,caption,lx,ly)
                    add_image(record,blobs,case["id"],member,original,x,y,scale,wrap)
            record["specimens"][key]=dict(id=case["id"],reference=case["references"])
    return record,blobs


def publish(build=False):
    record,blobs=material()
    return publish_plate(record,blobs,RECEIPT,(16,75),build)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    publish(not parser.parse_args().verify)
