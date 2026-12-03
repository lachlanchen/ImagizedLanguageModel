"""Build or verify the coordination figure from the frozen native replies."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_opening_choice import file_hash, put_image
from scripts.figure_optical_event_arguments import word_boxes
from scripts.figure_paired_word_binding import raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

SOURCE = ROOT / "references/evidence/coordination_endpoint"
RECEIPT = EV / "coordination_endpoint_article_figure.json"
ARMS = ("learned", "one_word", "boundary")
FIGURE = "Learning_how_many_source_words_to_repeat"


def material():
    result = read(SOURCE / "result.json")
    freeze = read(SOURCE / "freeze.json")
    replay = read(SOURCE / "cli_replay.json")
    recount = read(SOURCE / "independent_recount.json")
    require(file_hash(SOURCE / "result.json") == recount["result_sha256"] and recount["verified"],
            "Pixel recount does not certify the result")
    require(replay["freeze_sha256"] == result["freeze_sha256"] == file_hash(SOURCE / "freeze.json"),
            "Restored replies and scores use different freezes")
    require(file_hash(SOURCE / "answers.zip") == freeze["files"]["answers.zip"],
            "Archive differs from output freeze")
    rows = [["Reference criterion", "Pages", "Learned", "One word", "Boundary"]]
    for title, panel, key in [
        ("First clause", "all", "first"),
        ("Second clause", "all", "second"),
        ("Both clauses", "all", "joint"),
        ("Both clauses on both inputs", "multi", "paired_joint"),
    ]:
        group = result["panels"][panel]
        rows.append([title, str(group["n"]), *[str(group["correct"][arm][key]) for arm in ARMS]])
    labels = [
        ["a   Exact DiscoFuse revisions", 4, 0, 500, 20, 17, "heading"],
        ["b   First held page  ·  Cyrene", 4, 161, 520, 23, 17, "heading"],
        ["Original source", 4, 187, 500, 17, 13, "axis"],
        ["Learned reply", 4, 246, 500, 17, 13, "axis"],
        ["Changed source opening", 4, 337, 312, 18, 13, "axis"],
        ["Changed reply, second opening", 319, 337, 330, 18, 13, "axis"],
        ["c   Development page  ·  The band", 4, 388, 550, 23, 17, "heading"],
        ["Original source", 4, 416, 500, 18, 13, "axis"],
        ["Learned reply", 4, 475, 500, 18, 13, "axis"],
    ]
    table = dict(x=4, y=28, height=124, columns=[248, 76, 91, 101, 125], size=14)
    record = dict(file=FIGURE, result=file_hash(SOURCE / "result.json"),
                  freeze=result["freeze_sha256"], recount=file_hash(SOURCE / "independent_recount.json"),
                  cli_replay=file_hash(SOURCE / "cli_replay.json"), archive=freeze["files"]["answers.zip"],
                  table=rows, layout=dict(width=656, height=555, labels=labels, table=table),
                  details=[], notes="Original pictured source and answer strips in release order. "
                  "Only white space is reduced. The two changed openings are excerpts. "
                  "DiscoFuse Wikipedia, from Wikipedia contributors, CC BY-SA 3.0.")
    blobs = []
    examples = {r["side"]: r for r in replay["checks"] if r["arm"] == "learned"}
    with ZipFile(SOURCE / "answers.zip") as archive:
        for side, field, area, start in [
            ("original", "source", (4, 207, 638, 36), None),
            ("original", "answer", (4, 266, 638, 65), None),
            ("changed", "source", (4, 359, 295, 21), 0),
            ("changed", "answer", (319, 359, 320, 21), 11),
            ("band", "source", (4, 437, 638, 35), None),
            ("band", "answer", (4, 496, 638, 51), None),
        ]:
            entry = examples[side]
            member = entry[field] + ".png"
            original = archive.read(member)
            suffix = "learned" if field == "answer" else "source"
            require(sha(original) == entry[field] and
                    (SOURCE / "examples" / f"{side}-{suffix}.png").read_bytes() == original,
                    "Example differs from the frozen PNG")
            if start is None:
                put_image(record, blobs, archive, member, entry["id"], f"{side} {field}", area)
                continue
            with Image.open(BytesIO(original)) as page:
                words = word_boxes(page)
                first, third = words[start], words[start + 2]
                require(first[1] == third[1], "Excerpt crosses a native row")
                rect = [first[0], first[1], third[2], third[3]]
                strip = compact_rows(raw_png(page.crop(rect)))
                blob = raw_png(strip)
                x, y, w, h = area
                scale = min(1, w / strip.width, h / strip.height)
                record["details"].append(dict(case=entry["id"], label=f"changed {field} opening",
                                              member=member, original_size=list(page.size),
                                              source_rectangle=rect, display_sha256=sha(blob),
                                              box_css=[x, y, strip.width * scale, strip.height * scale]))
                blobs.append(blob)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=(33, 117))
    if build:
        with TemporaryDirectory(prefix="ilm-coordination-figure-") as tmp:
            stage = Path(tmp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (FIGURE + ext), FIG / (FIGURE + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(RECEIPT), "Published coordination figure differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
