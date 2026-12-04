"""Publish the paired dictionary-writing scores and their two distinct native examples."""

from argparse import ArgumentParser
import json
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
REVIEW = EVIDENCE / "visual_dictionary_assessment"
WRITER = EVIDENCE / "visual_dictionary_writer"
RECALL = EVIDENCE / "visual_dictionary_head_query"
RECEIPT = EV / "visual_dictionary_writer_figure.json"
NAME = "Dictionary_breadth_and_the_meaning_of_a_pictured_usage"


def add_bound_strip(record, blobs, case, member, digest, specimens, raw, x, y, scale):
    data = specimens.read(member)
    require(sha(data) == digest and data == raw.read(digest + ".png"),
            "Strip differs from the bound original: " + member)
    add_image(record, blobs, case, member, data, x, y, scale)


def material():
    result = read(REVIEW / "result.json")
    exact = read(REVIEW / "exact.json")
    freeze = read(WRITER / "freeze.json")
    recall = read(RECALL / "result.json")
    fit = file_hash(ROOT / "models/visual_dictionary_writer/comparison.json")
    require(file_hash(WRITER / "freeze.json") == exact["freeze"] == result["freeze"]
            == recall["freeze_sha256"] and recall["comparison_sha256"] == fit,
            "The training comparison and output freeze must agree across studies")
    for folder, files in ((WRITER, freeze["files"]), (REVIEW, result["files"]), (RECALL, recall["files"])):
        for name, digest in files.items():
            require(file_hash(folder / name) == digest, "Evidence differs: " + name)
    primary = result["readers"]["primary"]
    second = result["readers"]["secondary"]
    arms = ("broad", "repeated", "retrieval", "prior", "exchanged")
    require(all(primary["arms"][arm]["both"] == second["arms"][arm]["both"] for arm in arms),
            "The paired-head row differs by reader")
    table = [["Outcome", "Broad", "Repeat", "Retrieval", "Prior", "Exchange"]]
    for title, counts in (
        ("Whole gloss, primary reader (64)", [primary["arms"][a]["whole"] for a in arms]),
        ("Whole gloss, second reader (64)", [second["arms"][a]["whole"] for a in arms]),
        ("Both usages, each reader (32)", [primary["arms"][a]["both"] for a in arms]),
        ("Exact attached gloss (408)", [exact["arms"][a]["exact"] for a in arms]),
    ):
        table.append([title, *map(str, counts)])
    record = dict(file=NAME, score=file_hash(REVIEW / "result.json"), freeze=result["freeze"],
                  exact=result["files"]["exact.json"], ballots=result["ballots"],
                  archive=result["files"]["specimens.zip"], recall=file_hash(RECALL / "result.json"),
                  recall_archive=recall["files"]["specimens.zip"], comparison=fit, table=table, details=[],
                  layout=dict(width=656, height=482, labels=[],
                              table=dict(x=4, y=28, height=107, columns=[240, 73, 73, 89, 76, 97], size=13)),
                  notes="All inputs and complete outputs in b come from the first registered "
                        "loss against retrieval. Panel c is the first eligible compound in the "
                        "training-headword check. English Wiktionary contributors via Kaikki, CC BY-SA 4.0.")
    blobs = []
    label(record, "a   Free definitions after 158,173 dictionary presentations per fit", 4, 0, True)
    label(record, "b   First complete meaning lost to retrieval", 4, 155, True)
    label(record, "Headword", 4, 193)
    label(record, "Chinese usage", 194, 193)
    for title, y in (("Broad dictionary", 232), ("Repeated entries", 266), ("Retrieval", 300)):
        label(record, title, 4, y)
    group = "first_loss_vs_retrieval"
    selection = primary["specimens"][group]
    require(selection == second["specimens"][group], "Readers differ on first loss")
    cases = read(WRITER / "emissions.json")["cases"]
    case, = [c for c in cases if c["id"] == selection["head_id"]]
    pos, = [i for i, e in enumerate(case["examples"]) if e["id"] == selection["example_id"]]
    example = case["examples"][pos]
    usage = f"usage_{pos}"
    with ZipFile(REVIEW / "specimens.zip") as specimens, ZipFile(WRITER / "pixels.zip") as raw:
        for role, digest, x, y, scale in (
            ("head", case["head"], 94, 187, .8),
            (usage, example["png"], 314, 187, .8),
            (usage + "_broad", example["arms"]["broad"]["png"], 142, 230, .55),
            (usage + "_repeated", example["arms"]["repeated"]["png"], 142, 264, .55),
            (usage + "_retrieval", example["arms"]["retrieval"]["png"], 142, 298, .55),
        ):
            member = group + "/" + role + ".png"
            require(result["specimen_pngs"][member] == digest, "Joined assessment differs")
            add_bound_strip(record, blobs, case["id"], member, digest, specimens, raw, x, y, scale)
    label(record, "c   First training compound queried as a dictionary headword", 4, 343, True)
    for title, y in (("Dictionary input", 384), ("Training gloss", 418), ("Broad dictionary", 452)):
        label(record, title, 4, y)
    group = "broad_first_miss"
    with ZipFile(RECALL / "specimens.zip") as specimens, ZipFile(RECALL / "pixels.zip") as raw:
        case = json.loads(specimens.read(group + "/case.json"))
        require(case["id"] == recall["examples"][group], "Compound specimen differs")
        for role, digest, y, scale in (
            ("usage_as_head", case["compound"], 378, .8),
            ("train_gloss_00", case["train_glosses"][0]["png"], 416, .55),
            ("broad_dictionary", case["broad"]["dictionary"]["png"], 450, .55),
        ):
            add_bound_strip(record, blobs, case["id"], group + "/" + role + ".png",
                            digest, specimens, raw, 142, y, scale)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (21, 105), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
