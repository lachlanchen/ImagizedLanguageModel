"""Show the first supported English gloss gained and lost against full-gloss retrieval."""

from argparse import ArgumentParser
from io import BytesIO
from PIL import Image
import json
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

PUB = ROOT / "references/evidence"
REVIEW = PUB / "visual_usage_planner_assessment"
WRITER = PUB / "visual_usage_planner"
CAPACITY = PUB / "usage_planner_capacity"
NAME = "Choosing_a_word_and_frame_for_a_Chinese_usage"
RECEIPT = EV / "visual_usage_planner_figure.json"


def material():
    result = read(REVIEW / "result.json")
    exact = read(REVIEW / "exact.json")
    freeze = read(WRITER / "freeze.json")
    require(
        file_hash(WRITER / "freeze.json") == result["freeze"] == exact["freeze"],
        "Output freeze differs",
    )
    for location, files in ((WRITER, freeze["files"]), (REVIEW, result["files"])):
        for name, key in files.items():
            require(
                file_hash(location / name) == key, f"Archived evidence differs: {name}"
            )
    capacity = read(CAPACITY / "result.json")
    require(
        capacity["freeze"] == result["freeze"]
        and capacity["exact_receipt"] == result["files"]["exact.json"]
        and capacity["constructions_sha256"]
        == file_hash(CAPACITY / "constructions.jsonl.gz"),
        "Capacity ledger differs",
    )
    arms = ("planned", "retrieval", "exchanged", "prior")
    table = [["Outcome", "Planner", "Retrieval", "Exchange", "Earlier writer"]]
    table.append(
        [
            "Exact dictionary gloss (408)",
            *[str(exact["arms"][a]["exact"]) for a in arms],
        ]
    )
    table.append(
        [
            "Grammatical gloss (48)",
            *[str(result["arms"][a]["counts"]["grammatical_yes"]) for a in arms],
        ]
    )
    table.append(
        ["Whole meaning (48)", *[str(result["arms"][a]["whole"]) for a in arms]]
    )
    table.append(
        ["Both meanings (24 heads)", *[str(result["arms"][a]["both"]) for a in arms]]
    )
    record = dict(
        file=NAME,
        score=file_hash(REVIEW / "result.json"),
        exact=result["files"]["exact.json"],
        capacity=file_hash(CAPACITY / "result.json"),
        archive=result["files"]["specimens.zip"],
        freeze=result["freeze"],
        ballot=result["ballot_sha256"],
        table=table,
        details=[],
        layout=dict(
            width=656,
            height=497,
            labels=[],
            table=dict(
                x=4, y=28, height=106, columns=[222, 88, 104, 106, 128], size=13
            ),
        ),
        notes="Original headword, usage and complete native English replies for the first masked "
        "gain and loss over whole-gloss retrieval in source order. "
        "The wrapping preserves every 32-by-32 tile. English Wiktionary contributors via "
        "Kaikki, CC BY-SA 4.0. The source and the two output roles are identified separately.",
    )
    blobs = []
    label(record, "a   Writing without a list of candidate definitions", 4, 0, True)
    with ZipFile(REVIEW / "specimens.zip") as specimens, ZipFile(
        WRITER / "pixels.zip"
    ) as raw:
        for group, title, y in (
            (
                "first_gain_over_retrieval",
                "b   First supported gloss gained over retrieval",
                158,
            ),
            (
                "first_loss_to_retrieval",
                "c   First supported gloss lost to retrieval",
                323,
            ),
        ):
            case = json.loads(specimens.read(group + "/case.json"))
            chosen = result["specimens"][group]
            require(case["selection"] == chosen, "Registered specimen differs")
            (pos,) = [
                i
                for i, e in enumerate(case["examples"])
                if e["id"] == chosen["example_id"]
            ]
            usage = f"example_{pos}"
            label(record, title, 4, y, True)
            label(record, "Head", 4, y + 36)
            label(record, "Chinese usage", 130, y + 36)
            label(record, "Planner", 4, y + 77)
            label(record, "Retrieval", 4, y + 122)
            for role, x, dy, scale in (
                ("head", 54, 31, 0.82),
                (usage, 248, 31, 0.82),
                (usage + "_planned", 102, 75, 0.56),
                (usage + "_retrieval", 102, 120, 0.56),
            ):
                member = group + "/" + role + ".png"
                data = specimens.read(member)
                require(
                    sha(data) == case["files"][role]
                    and data == raw.read(sha(data) + ".png"),
                    "A displayed strip differs from the original emission archive",
                )
                # A strip up to 30 cells fits at this scale in the answer column.
                with Image.open(BytesIO(data)) as im:
                    wrap = 30 if im.width > 30 * 32 else None
                add_image(
                    record,
                    blobs,
                    chosen["head_id"],
                    member,
                    data,
                    x,
                    y + dy,
                    scale,
                    wrap,
                )
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (21, 103), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
