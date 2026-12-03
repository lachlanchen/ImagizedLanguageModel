"""Make the edit-decision plate from the sealed real-ink comparison."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_opening_choice import file_hash
from scripts.figure_paired_word_binding import raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

PUBLIC = ROOT / "references/evidence/edit_utility"
NAME = "Deciding_whether_to_change_a_pictured_sentence"
RECEIPT = EV / "edit_utility_article_figure.json"
ARMS = ("full", "restricted", "pointer", "identity", "old", "exchanged")


def material():
    score = read(PUBLIC / "score.json")
    roster = read(PUBLIC / "roster.json")
    require(file_hash(PUBLIC / "roster.json") == score["bindings"]["roster_sha256"], "Roster seal differs")
    cases = score["cases"]
    require([c["id"] for c in cases] == [c["id"] for c in roster["fresh"]], "Evaluation order differs")
    components = {c["component"] for c in cases}
    require(len(cases) == len(components) == 256 and components.isdisjoint(
            c["component"] for c in roster["calibration"]), "Fresh components differ")
    table = [["Outcome", "Full", "Restricted", "Pointer", "Copy", "Rules", "Exchanged"]]
    changed = [c for c in cases if c["all_feasible_change"]]
    for label, key, group in (("Exact on all 256 pages", "summary", cases),
                             ("Exact, must edit (165)", "change_required", changed)):
        counts = {arm: sum(bool(c["exact"][arm]) for c in group) for arm in ARMS}
        require(counts == score[key]["exact"] and len(group) == score[key]["pages"], "Exact counts differ")
        table.append([label, *[str(counts[a]) for a in ARMS]])
    edits = {arm: sum(c["changed"][arm] for c in cases) for arm in ARMS}
    require(edits == score["summary"]["edits"], "Edits differ")
    table.append(["Edited (of 256)", *[str(edits[a]) for a in ARMS]])
    labels = [["a   Complete reference matches and changes to the original sentence", 4,0,647,23,16,"heading"]]
    details, blobs = [], []
    require(file_hash(PUBLIC / "specimens.zip") == score["specimens_sha256"], "Specimens differ")
    with ZipFile(PUBLIC / "specimens.zip") as archive:
        for kind, top, heading in (("gain",157,"b   First exact gain over copying"), ("loss",345,"c   First exact loss against copying")):
            spec = score["specimens"][kind]
            outcomes = [i for i,c in enumerate(cases) if c["exact"]["full"] == (kind == "gain")
                        and c["exact"]["identity"] == (kind == "loss")]
            case = cases[outcomes[0]]
            require(outcomes[0] == spec["panel_index"] and case["id"] == spec["id"]
                    and case["manifest_index"] == spec["manifest_index"], "Paired selection differs")
            require(all(sha(archive.read(n)) == h for n,h in spec["files_sha256"].items()), "Original PNG differs")
            require(case["output_sha256"]["restricted"] == case["output_sha256"]["pointer"]
                    == case["output_sha256"]["full" if kind == "gain" else "identity"], "Shared reply differs")
            labels.extend([[heading,4,top,346,23,17,"heading"],["Pictured title",357,top+2,102,19,13,"axis"]])
            positions = [("source", "", top+3), ("identity", "Copied sentence" if kind == "gain" else "Copy, restricted and original pointer", top+55),
                         ("full", "Full, restricted and original pointer" if kind == "gain" else "Full policy", top+130)]
            for role, label, y in positions:
                member = f"{kind}/{role}.png"
                data = archive.read(member)
                title = role == "source"
                expected = case["source_sha256"] if title else case["output_sha256"][role]
                require(sha(data) == expected, "Displayed PNG has a different source")
                if not title:
                    labels.append([label,4,y-21,430,18,13,"axis"])
                with Image.open(BytesIO(data)) as im:
                    if title:
                        require(im.crop((0,32,im.width,64)).getextrema() == (127,127), "Incomplete title crop")
                    rect = [0,0,im.width,32 if title else im.height]
                    strip = compact_rows(raw_png(im.crop(rect)))
                    size = list(im.size)
                image = raw_png(strip)
                left = 462 if title else 4
                scale = min(1,(648-left)/strip.width)
                details.append(dict(case=case["id"],label=role,member=member,original_sha256=sha(data),
                                    source_rectangle=rect,original_size=size,display_sha256=sha(image),
                                    box_css=[left,y,strip.width*scale,strip.height*scale]))
                blobs.append(image)
    return dict(file=NAME,score=file_hash(PUBLIC/"score.json"),roster=file_hash(PUBLIC/"roster.json"),
                archive=score["specimens_sha256"],freeze=score["freeze_sha256"],table=table,details=details,
                layout=dict(width=656,height=527,labels=labels,
                            table=dict(x=4,y=28,height=108,columns=[188,53,91,77,60,62,117],size=13)),
                notes="Original Wikipedia title and output pixels via Choi et al., Decontextualization, "
                      "CC BY-SA 3.0. Only blank spacing is reduced in title and complete answer strips."), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=(30,112))
    if build:
        with TemporaryDirectory(prefix="ilm-edit-utility-figure-") as tmp:
            stage = Path(tmp)
            export(stage,record,blobs,Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage,record,blobs,**options)
            for ext in EXTENSIONS:
                copyfile(stage/(NAME+ext),FIG/(NAME+ext))
        RECEIPT.write_text(json.dumps(record,indent=2)+"\n")
    else:
        record["outputs"] = check(FIG,record,blobs,**options)
        require(record == read(RECEIPT), "Edit utility figure receipt differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
