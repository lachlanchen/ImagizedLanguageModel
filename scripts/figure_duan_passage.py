"""Verify the two original Kangxi lines against the writer and masked assessment."""
from argparse import ArgumentParser
import json
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
PUBLIC = EVIDENCE / "classical_evidence_review"
WRITER = EVIDENCE / "duan_historical_passage"
RECEIPT = EV / "duan_passage_article_figure.json"
NAME = "When_a_dictionary_quotation_explains_the_clause"


def material():
    score = read(PUBLIC / "score.json")
    freeze = read(WRITER / "freeze.json")
    replay = read(WRITER / "replay.json")
    require(file_hash(WRITER / "freeze.json") == score["freeze"] == replay["freeze_sha256"],
            "Writer freeze differs")
    for folder, entries in ((PUBLIC, score["files"]), (WRITER, freeze["files"])):
        for name, digest in entries.items():
            require(file_hash(folder / name) == digest, f"Evidence differs: {name}")
    cases = {r["id"]: r for r in read(WRITER / "emissions.json")["cases"]}
    semantics = score["semantic"]
    arms = ("learned", "bm25", "quote_only", "exchanged", "prior")
    counts = score["physical"]["arms"]
    table = [["Outcome", "Learned", "BM25", "Bare quote", "Exchange", "Prior"]]
    for title, field in (("Blank reply (128 families)", "empty"),
                         ("Exact Duan note (88 printable)", "exact")):
        table.append([title, *[str(counts[arm][field]) for arm in arms]])
    table.append(["Both reviewers credit (24)", *[str(semantics["both"]["counts"][arm]) for arm in arms]])
    labels = [["a   Passage selection on reserved headword families", 4, 0, 648, 22, 17, "heading"]]
    details, blobs, addresses = [], [], {}
    with ZipFile(PUBLIC / "specimens.zip") as specimens, ZipFile(WRITER / "pixels.zip") as original:
        for name, y, title in (("first_joint_support", 138, "b   First explanation credited by both reviewers"),
                               ("first_wrong_topic_with_evidence", 291, "c   First quotation both reviewers judged off topic")):
            case = json.loads(specimens.read(name + "/source.json"))
            case_id = semantics["specimen_ids"][name]
            row = cases[case_id]
            require(case["id"] == case_id and case["witnesses"]["learned"] == row["arms"]["learned"]["witness"],
                    "Specimen source or attribution differs")
            unit, = case["witnesses"]["learned"]["units"]
            addresses[case_id] = unit
            answer = specimens.read(name + "/learned.png")
            require(answer == specimens.read(name + "/unit_01.png") == specimens.read(name + "/bm25.png")
                    == specimens.read(name + "/quote_only.png") and sha(answer) == unit["png"],
                    "The original printed line, answer or controls differ")
            labels.extend([[title, 4, y, 648, 22, 17, "heading"],
                           ["Headword", 4, y+27, 84, 18, 13, "axis"],
                           ["Requested clause", 110, y+27, 465, 18, 13, "axis"],
                           [f"Writer reply · complete source line {unit['line']}", 4, y+84, 648, 18, 13, "axis"]])
            for role, key, x, dy, scale in (("head", row["head"], 4, 48, .83),
                                            ("lemma", row["source"], 110, 48, .83),
                                            ("learned", row["arms"]["learned"]["png"], 4, 106,
                                             .625 if name == "first_joint_support" else .86)):
                member = name + "/" + role + ".png"
                data = specimens.read(member)
                require(sha(data) == case["original_png_sha256"][role] == key
                        and data == original.read(key + ".png"), "Original image differs")
                place_png(details, blobs, case_id, role, member, data, x, y+dy, scale)
    return dict(file=NAME, score=file_hash(PUBLIC / "score.json"), freeze=score["freeze"],
                archive=score["files"]["specimens.zip"], replay=file_hash(WRITER / "replay.json"),
                ballots=semantics["ballot_sha256"], addresses=addresses, table=table, details=details,
                layout=dict(width=656, height=430, labels=labels,
                            table=dict(x=4, y=29, height=96, columns=[224,80,75,93,91,85], size=13)),
                notes="Original images of the requested headword, clause and full reply. Each reply is "
                "identical to its printed unit, BM25 and bare quotation in these two cases. The excerpts "
                "adapt the Open Kangxi transcription of the Tongwen Shuju edition, CC BY-SA 3.0. "
                "The score receipt records the edition, source offsets, printed unit and PNG hashes."), blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (21, 100), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
