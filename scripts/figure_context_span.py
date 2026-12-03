"""Rebuild the paired contextual span examples from the public frozen score."""

from argparse import ArgumentParser
from collections import Counter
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

PUBLIC = ROOT / "references/evidence/context_span_writer"
NAME = "Pointing_to_a_context_span_for_one_edit"
RECEIPT = EV / "context_span_article_figure.json"
ARMS = ("trained", "old", "identity", "exchanged")


def material():
    score = read(PUBLIC / "score.json")
    cases = score["cases"]
    require(score["manifest"] == dict(split="dev", start=256, count=256)
            and [c["manifest_index"] for c in cases] == list(range(256,512)), "Wrong development panel")
    require(file_hash(PUBLIC / "specimens.zip") == score["specimens_sha256"], "Specimen archive differs")
    table = [["Population", "Pages", "Pointer", "Prior editor", "Copy", "Exchanged"]]
    for name, key, group in (("Full development panel", "summary", cases),
                             ("Every reference requires an edit", "change_required",
                              [c for c in cases if c["all_feasible_change"]])):
        stats = score[key]
        counts = {a:sum(bool(c["exact"][a]) for c in group) for a in ARMS}
        require(len(group) == stats["pages"] and counts == stats["exact"], "Arm totals differ")
        require(Counter(c["stage"] for c in group) == stats["stages"] and
                sum(c["shortlisted"] for c in group) == stats["shortlist_ceiling"] and
                sum(c["motor_reachable"] for c in group) == stats["full_motor_ceiling"], "Candidate counts differ")
        table.append([name, str(len(group)), *[str(counts[a]) for a in ARMS]])
    labels = [["a   Complete matches to human revisions on fresh pages", 4, 0, 648, 24, 17, "heading"]]
    details, blobs = [], []
    with ZipFile(PUBLIC / "specimens.zip") as z:
        for kind, top, panel in (("gain", 119, "b   First exact gain"), ("loss", 356, "c   First exact loss")):
            spec = score["specimens"][kind]
            case = cases[spec["panel_index"]]
            require(spec["manifest_index"] == case["manifest_index"] and case["id"] == spec["id"],
                    "Specimen case differs")
            for arm in ARMS[1:]:
                selected = [c for c in cases if c["exact"]["trained"] == (kind == "gain")
                            and c["exact"][arm] == (kind == "loss")]
                require(selected[0]["id"] == spec["id"] and len(selected) ==
                        score["summary"]["trained_vs"][arm]["gains" if kind == "gain" else "losses"], "First paired outcome differs")
            require(all(sha(z.read(n)) == h for n,h in spec["files_sha256"].items()),
                    "Specimen member differs")
            require(case["output_sha256"]["identity"] == case["output_sha256"]["old"],
                    "Prior and identity images differ in selected example")
            labels.extend([[panel,4,top,230,24,17,"heading"],
                           ["Pictured title",263,top+2,100,19,13,"axis"]])
            positions = [("source", "", top+3), ("identity", "Copy and prior editor", top+54),
                         ("trained", "Learned pointer", top+(121 if kind == "gain" else 144))]
            if kind == "gain":
                positions.append(("exchanged", "Pointer with exchanged context", top+188))
            for role, label, y in positions:
                name = f"{kind}/{role}.png"
                data = z.read(name)
                expected = case["source_sha256"] if role == "source" else case["output_sha256"][role]
                require(sha(data) == expected, "Score does not bind displayed source")
                title = role == "source"
                if not title:
                    labels.append([label,4,y-21,430,18,13,"axis"])
                with Image.open(BytesIO(data)) as im:
                    if title:
                        require(im.crop((0,32,im.width,64)).getextrema() == (127,127), "Incomplete title")
                    rect = [0,0,im.width,32 if title else im.height]
                    strip = compact_rows(raw_png(im.crop(rect)))
                    size = list(im.size)
                image = raw_png(strip)
                x = 365 if title else 4
                scale = min(1, (648-x)/strip.width)
                details.append(dict(case=case["id"], label=role, member=name, original_sha256=sha(data),
                                    source_rectangle=rect, original_size=size, display_sha256=sha(image),
                                    box_css=[x,y,strip.width*scale,strip.height*scale]))
                blobs.append(image)
    return dict(file=NAME, score=file_hash(PUBLIC/"score.json"), specimens=score["specimens_sha256"],
                freeze=score["joint_freeze_sha256"], details=details, table=table,
                layout=dict(width=656,height=558,labels=labels,
                            table=dict(x=4,y=28,height=78,columns=[220,68,76,105,63,116],size=13)),
                notes="Wikipedia contributors via Choi et al., Decontextualization, CC BY-SA 3.0. "
                      "Aligned PNGs with only blank spacing reduced in the displayed title and answer strips."), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=(32,90))
    if build:
        with TemporaryDirectory(prefix="ilm-context-span-figure-") as tmp:
            stage = Path(tmp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        RECEIPT.write_text(json.dumps(record,indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(RECEIPT), "Context span figure receipt differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
