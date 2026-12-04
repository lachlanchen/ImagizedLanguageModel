"""Pair held-out topic codes with the complete native OBIMD input strips."""

from argparse import ArgumentParser
from io import BytesIO
from zipfile import ZipFile

from PIL import Image

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha


EVIDENCE = ROOT / "references/evidence"
ASSESS = EVIDENCE / "hyz_pictured_facts_assessment"
NATIVE = EVIDENCE / "hyz_pictured_facts"
RECEIPT = ROOT / "publication/ilm-nature/evidence/hyz_topic_figure.json"
NAME = "Reading_the_subject_of_a_Huayuanzhuang_account"
ARMS = ("context","bag","nearest","majority")


def material():
    result = read(ASSESS / "result.json")
    freeze = read(NATIVE / "freeze.json")
    require(file_hash(NATIVE / "freeze.json") == result["freeze_sha256"], "Different topic release")
    recount = read(ASSESS / "recount.json")
    require(recount["result_sha256"] == file_hash(ASSESS / "result.json"), "Independent topic recount differs")
    require(file_hash(NATIVE / "outputs.jsonl.gz") == freeze["files"]["outputs.jsonl.gz"], "Native topic ledger differs")
    for member, digest in result["files"].items():
        require(file_hash(ASSESS / member) == digest, "Different scored file " + member)
    rows = ledger(ASSESS / "scores.jsonl.gz")
    cases = {r["id"]: r for r in rows}
    native = {r["id"]: r for r in ledger(NATIVE / "outputs.jsonl.gz")}
    require(len(native) == len(cases) == result["accounts"], "Topic cohort differs")
    table = [["Topic score", "Cases", "Ordered", "Unordered", "Nearest", "Majority"]]
    for paired in (False,True):
        for view,title in (("facsimile","Hand copy"),("rubbing","Rubbing")):
            if paired:
                stats = result["contrasts"]["topic"]
                values = stats["both"][view]
                n = stats["pairs"]
                title += " · both"
            else:
                stats = result["fields"]["combined"]["topic"]
                values = stats["hits"][view]
                n = stats["n"]
                require(all(values[k] == sum(r["views"][view][k]["topic"] == r["gold"].get("topic")
                                             for r in rows if "topic" in r["gold"]) for k in ARMS),
                        "Topic totals differ")
            table.append([title,str(n),*[str(values[k]) for k in ARMS]])
    record = dict(file=NAME, table=table, details=[], cases=[], score=file_hash(ASSESS/"result.json"),
                  freeze=result["freeze_sha256"], archive=result["files"]["specimens.zip"],
                  layout=dict(width=656, height=430, labels=[],
                              table=dict(x=4, y=27, height=113, columns=[167,65,99,117,97,103], size=14)),
                  notes="OBIMD original normalized sign strips, CC BY 4.0. Each strip is the complete "
                        "frozen input. Codes show the edition-derived target, the ordered reader, "
                        "and the nearest labelled example in the piece-excluded fold.")
    label(record,"a   Exact topic for one account or for both accounts on a piece",4,0,True)
    label(record,"b   First gain over nearest",4,166,True)
    label(record,"c   First loss to nearest",338,166,True)
    label(record,"d   The ordered reader’s one correct pair on hand copies",4,337,True)
    specs = read(ASSESS / "specimens.json")
    blobs = []
    samples = []
    for i,(view,title) in enumerate((("facsimile","Hand copy"),("rubbing","Rubbing"))):
        for j,kind in enumerate(("first_gain_vs_nearest","first_loss_vs_nearest")):
            c, = specs[view][kind]
            samples.append((view,title,c,4 + 334*j,192 + 69*i))
    for j,c in enumerate(specs["facsimile"]["first_both_topic"]):
        samples.append(("facsimile","Hand copy",c,4 + 334*j,364))
    require(len(samples)==6,"First contrasts differ")
    with ZipFile(ASSESS/"specimens.zip") as z:
        for view,title,c,x,y in samples:
            ident = c["id"]
            row = cases[ident]
            require(c["gold"]==row["gold"]["topic"] and
                    all(c["predictions"][k]==native[ident]["views"][view][k]["topic"] for k in ARMS),
                    "Code differs from emitted answer")
            data = z.read(c["member"])
            require(sha(data)==c["source"]==native[ident]["sources"][view], "Source image differs")
            with Image.open(BytesIO(data)) as im:
                require(im.size == (64*len(c["sign_boxes_xywh"]),64), "Source coordinates differ")
            label(record,title+"  "+c["account"],x,y)
            place_png(record["details"],blobs,ident,view,c["member"],data,x,y+20,22/64)
            codes = [c["gold"], c["predictions"]["context"], c["predictions"]["nearest"]]
            label(record, "  /  ".join(codes), x, y+44)
            record["cases"].append(dict(id=ident,account=c["account"],view=view,codes=codes,
                                        source=c["source"],english_addresses=c["english_addresses"]))
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (18,114), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
