"""Compare matched cue labels and display the registered loss of a supported gloss."""

from argparse import ArgumentParser
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
ASSESSMENT = EVIDENCE / "visual_cue_assessment"
WRITER = EVIDENCE / "visual_cue_writer"
TRACE = EVIDENCE / "visual_cue_word_trace"
SLOT = EVIDENCE / "visual_cue_slot_intervention"
SHORTLIST = EVIDENCE / "visual_cue_shortlist"
RECEIPT = EV / "visual_cue_writer_figure.json"
NAME = "Following_a_predicted_word_in_a_free_definition"


def material():
    result = read(ASSESSMENT / "result.json")
    exact = read(ASSESSMENT / "exact.json")
    trace = read(TRACE / "result.json")
    freeze = read(WRITER / "freeze.json")
    for folder, hashes in ((ASSESSMENT, result["files"]), (WRITER, freeze["files"])):
        for name, digest in hashes.items():
            require(file_hash(folder / name) == digest, f"Evidence differs: {name}")
    require(
        result["freeze_sha256"] == file_hash(WRITER / "freeze.json")
        == trace["freeze_sha256"] == exact["freeze"],
        "Joins use different outputs",
    )
    require(
        trace["exact_ledger_sha256"] == exact["ledger_sha256"]
        and trace["rows_sha256"] == file_hash(TRACE / "rows.jsonl.gz"),
        "Word trace does not match the per-usage records",
    )
    arms = ("true_cue", "swapped_cue")
    table = [["Outcome", "Genuine labels", "Swapped labels"]]
    for title, counts in (
        ("Predicted word in reply (408 usages)", [trace["arms"][a]["emitted"] for a in arms]),
        ("Predicted word in attached gloss (408)", [trace["arms"][a]["own"] for a in arms]),
        ("Ended before the cap (408)", [exact["arms"][a]["stops"]["eos"] for a in arms]),
        ("Exact dictionary gloss (408)", [exact["arms"][a]["exact"] for a in arms]),
        ("Supported complete gloss (64)", [result["joint_whole"][a] for a in arms]),
    ):
        table.append([title, *map(str, counts)])
    record = dict(
        file=NAME, score=file_hash(ASSESSMENT / "result.json"), trace=file_hash(TRACE / "result.json"),
        freeze=result["freeze_sha256"], exact=result["files"]["exact.json"],
        archive=result["files"]["specimens.zip"], ballots=result["ballot_sha256"],
        table=table, details=[],
        layout=dict(width=656, height=509, labels=[],
                    table=dict(x=4, y=28, height=135, columns=[326, 157, 165], size=13)),
        notes="Panel c shows the first emitted and first omitted word under reference assistance. "
              "The supplied word images are exact crops of the dictionary target. "
              "First source-ordered loss against complete-gloss retrieval. The unassisted source and "
              "answer strips are bound to the original emitted bytes. The retrieved gloss wraps "
              "at original word boundaries. English Wiktionary contributors via Kaikki, CC BY-SA 4.0.",
    )
    blobs = []
    label(record, "a   Following the predicted word when writing freely", 4, 0, True)
    label(record, "b   First complete meaning lost to retrieval", 4, 186, True)
    label(record, "Headword", 4, 229)
    label(record, "Usage", 197, 229)
    label(record, "Genuine labels", 4, 271)
    label(record, "Swapped labels", 4, 306)
    label(record, "Retrieval", 4, 341)
    group = "first_loss_vs_retrieval"
    with ZipFile(ASSESSMENT / "specimens.zip") as specimens, ZipFile(WRITER / "pixels.zip") as raw:
        case = json.loads(specimens.read(group + "/case.json"))
        choice = result["readers"]["primary"]["specimens"][group]
        require(case["selection"] == choice and case["examples"][0]["id"] == choice["example_id"],
                "The specimen is not the registered usage")
        for role, x, y, scale, wrap in (
            ("head", 100, 222, 0.83, None),
            ("usage_0", 253, 222, 0.83, None),
            ("usage_0_true_cue", 124, 269, 0.50, None),
            ("usage_0_swapped_cue", 124, 304, 0.50, None),
            ("usage_0_retrieval", 124, 339, 0.50, 32),
        ):
            member = group + "/" + role + ".png"
            data = specimens.read(member)
            digest = case["original_png_sha256"][role]
            require(sha(data) == digest and data == raw.read(digest + ".png"),
                    "A displayed source or answer differs from the original")
            add_image(record, blobs, choice["head_id"], member, data, x, y, scale, wrap)
    add_assisted_examples(record, blobs)
    return record, blobs


def add_assisted_examples(record, blobs):
    slot = read(SLOT / "result.json")
    shortlist = read(SHORTLIST / "result.json")
    require(shortlist["ledger_sha256"] == file_hash(SHORTLIST / "rows.jsonl.gz"),
            "Shortlist count ledger differs")
    require(slot["pins"]["references/evidence/visual_cue_writer/freeze.json"] == record["freeze"],
            "Assisted comparisons use different writer outputs")
    for name, digest in slot["files"].items():
        require(file_hash(SLOT / name) == digest, f"Assisted evidence differs: {name}")
    record.update(slot=file_hash(SLOT / "result.json"), slot_archive=slot["files"]["specimens.zip"],
                  shortlist=file_hash(SHORTLIST / "result.json"))
    label(record, "c   Giving the writer one word from the attached definition", 4, 398, True)
    for title, x in (("Chinese usage", 4), ("Supplied word", 139), ("Free output", 324)):
        label(record, title, x, 427)
    with ZipFile(SLOT / "specimens.zip") as specimens, ZipFile(SLOT / "pixels.zip") as raw:
        for group, y in (("first_word_success", 452), ("first_word_failure", 480)):
            case = json.loads(specimens.read(group + "/case.json"))
            require(case["id"] == slot["specimens"][group], "Registered slot specimen differs")
            with Image.open(BytesIO(specimens.read(group + "/target.png"))) as target:
                lo, hi = case["selected"]["span"]
                with Image.open(BytesIO(specimens.read(group + "/cue.png"))) as word:
                    require(target.crop((lo * 32, 0, hi * 32, 32)).tobytes() == word.tobytes(),
                            "Supplied cue differs from the selected reference span")
            for role, digest, x, scale in (
                ("usage", case["usage_png"], 4, 0.66),
                ("cue", case["cue_png"], 139, 0.55),
                ("own", case["arms"]["own"]["png"], 324, 0.55),
            ):
                member = group + "/" + role + ".png"
                data = specimens.read(member)
                require(sha(data) == digest and data == raw.read(digest + ".png"),
                        "Displayed source, cue or free answer differs")
                add_image(record, blobs, case["id"], member, data, x, y, scale)


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (21, 133), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
