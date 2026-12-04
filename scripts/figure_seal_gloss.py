"""Show paired Shuowen clause decisions beside their original query and gallery images."""

from argparse import ArgumentParser
from io import BytesIO
from itertools import groupby
from zipfile import ZipFile

from PIL import Image

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
ASSESS = EVIDENCE / "shuowen_seal_gloss_assessment"
NATIVE = EVIDENCE / "shuowen_seal_gloss"
NAME = "Reading_Xus_opening_gloss_from_a_printed_seal"
RECEIPT = ROOT / "publication/ilm-nature/evidence/seal_gloss_figure.json"


def clause_label(record, head, gloss, center, top):
    # Full-width Han cells; rare extension-B characters have a separate font.
    size = 16
    x = center - (len(head) + 1 + len(gloss))*size/2
    for field in (head, gloss):
        for rare, group in groupby(field, key=lambda ch: ord(ch) > 0xffff):
            run = "".join(group)
            font = "HanaMinB" if rare else "HanaMinA"
            width = len(run)*size
            record["layout"]["labels"].append([run, x, top, width+6, 24, size, "note", font])
            x += width
        x += size


def material():
    result = read(ASSESS / "result.json")
    audit = read(ASSESS / "recount.json")
    require(file_hash(ASSESS / "result.json") == audit["assessment"], "Independent result differs")
    require(file_hash(ASSESS / "scores.jsonl.gz") == result["ledgers_sha256"], "Word ledger differs")
    require(file_hash(NATIVE / "freeze.json") == result["native_sha256"], "Frozen archive differs")
    panel = read(EVIDENCE / "seal_gloss_transfer/recount.json")
    require(panel["native_sha256"] == result["native_sha256"], "Transfer count uses another reader")
    scores = ledger(ASSESS / "scores.jsonl.gz")
    table = [["Exact Xu opening", "Learned", "Fixed optics", "Pixels", "Shuffled", "Closed learned"]]
    record = dict(file=NAME, score=audit["assessment"], freeze=result["native_sha256"],
                  recount=file_hash(ASSESS / "recount.json"), transfer=file_hash(EVIDENCE / "seal_gloss_transfer/recount.json"),
                  table=table, details=[], specimens=[], layout=dict(width=656,height=447,labels=[],
                  table=dict(x=4,y=27,height=66,columns=[147,87,105,76,86,147],size=14)),
                  notes="Original CODH seal crops, 1873 Chen Changzhi edition, Kyoto University and CODH, CC BY-SA 4.0. "
                        "Original EVOBC atlas tiles, CC BY-NC-SA 4.0. Xu text from the Shuowen transcription, Apache 2.0. "
                        "Text beneath each image gives its headword and the attached or returned opening clause.")
    label(record,"a   Which reader recovered the recorded opening clause?",4,0,True)
    label(record,"b   First gain and first loss relative to fixed optics",4,102,True)
    blobs = []
    for split_no, (split, split_name) in enumerate((("dev","Development"),("test","Test"))):
        split_score = result["splits"][split]
        order = ("open_learned","open_optical","open_pixel","open_shuffled","closed_learned")
        numbers = [split_score["counts"][arm]["gloss"] for arm in order]
        require(numbers == [panel["cohorts"][split][arm+"_exact"] for arm in order], "Counts differ")
        table.append([f"{split_name} ({split_score['n']})", *map(str,numbers)])
        emitted = {r["id"]:r for r in ledger(NATIVE / (split+".emissions.jsonl.gz"))}
        with ZipFile(NATIVE / (split+".pixels.zip")) as originals:
            for i, kind in enumerate(("gain","loss")):
                folder = ASSESS/"specimens"/split/kind
                example = read(folder/"entries.json")
                first = next(r for r in scores if r["split"]==split and
                             r["arms"]["open_learned"]["gloss"]==(kind=="gain") and
                             r["arms"]["open_optical"]["gloss"]==(kind=="loss"))
                row = emitted[first["id"]]
                gold = example["gold"]
                require(first["id"] == gold["id"] and first["gloss"] == gold["gloss"], "First specimen differs")
                center = 145 + 144*(2*split_no+i)
                label(record,("Dev. " if split=="dev" else "Test ")+kind,center-31,130)
                for j, role in enumerate(("source","open_learned","open_optical")):
                    if role == "source":
                        entry = gold
                        digest = row["source"]
                    else:
                        entry = row["arms"][role]
                        require(entry == example["comparisons"][role], "Selected gallery entry differs")
                        digest = entry["ref_image"]
                    path, = list(folder.glob(role+".jpg")) + list(folder.glob(role+".png"))
                    data = path.read_bytes()
                    require(sha(data)==digest and originals.read(digest+path.suffix)==data, "Original image differs")
                    y = 155 + j*95
                    with Image.open(BytesIO(data)) as im:
                        w,h = im.size
                    scale=min(100/w,64/h)
                    place_png(record["details"],blobs,first["id"],role,str(path.relative_to(ROOT)),
                              data,center-w*scale/2,y+(64-h*scale)/2,scale)
                    record["details"][-1]["content_type"] = "image/jpeg" if path.suffix==".jpg" else "image/png"
                    clause_label(record,entry["head"],entry["gloss"],center,y+66)
                    record["specimens"].append(dict(split=split,kind=kind,role=role,head=entry["head"],gloss=entry["gloss"],
                                                    entry=entry["xu_id"],raw=digest,source_id=first["id"],reference=entry.get("ref")))
    for j, lines in enumerate((("Original","query"),("Learned","match"),("Fixed","optics"))):
        for i, value in enumerate(lines):
            label(record,value,4,173+95*j+17*i)
    return record,blobs


def publish(build=False):
    record,blobs=material()
    return publish_plate(record,blobs,RECEIPT,(18,75),build)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    publish(not parser.parse_args().verify)
