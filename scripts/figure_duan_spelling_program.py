"""Verify the complete notes and assemble their original pictured sources and replies."""

from argparse import ArgumentParser
from gzip import open as open_gzip
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT
from scripts.figure_word_derivation import read, require, sha

PUBLIC = ROOT / "references/evidence/duan_spelling_program"
REVIEW = PUBLIC.parent / "duan_program_assessment"
NAME = "Completing_a_note_with_a_pictured_spelling"
RECEIPT = EV / "duan_program_article_figure.json"
COLUMNS = [183, 88, 94, 90, 79, 114]
ARMS = {"learned": "Learned program", "exchanged": "Exchange field", "slot_swap": "Exchange copy only",
        "lemma_only": "Select by clause only", "global": "Most frequent program", "prior": "Earlier glyph writer"}


def ledger(filename):
    with open_gzip(PUBLIC / filename, "rt") as stream:
        return [json.loads(line) for line in stream]


def material():
    score = read(PUBLIC / "score.json")
    reading = read(REVIEW / "reading.json")
    freeze = read(PUBLIC / "freeze.json")
    key = read(REVIEW / "review_key.json")
    require(score["freeze"] == file_hash(PUBLIC / "freeze.json") == reading["freeze"] == key["freeze"],
            "The two scores refer to different freezes")
    for name, digest in {**freeze["files"], **score["files"]}.items():
        require(file_hash(PUBLIC / name) == digest, f"Frozen writer file differs: {name}")
    for name, digest in (("blind/ballot.json", reading["ballot_sha256"]), ("blind/packet.json", reading["packet_sha256"])):
        require(file_hash(REVIEW / name) == digest, "Review binding differs")

    cases = ledger("clause_scores.jsonl.gz")
    notes = ledger("note_scores.jsonl.gz")
    votes = read(REVIEW / "blind/ballot.json")["votes"]
    require(sum(bool(c["references"]) for c in cases) == 891 and len(cases) == 1026, "Denominators differ")
    table = [["Writer", "Exact (891)", "Spelling (265)", "Group (292)", "Both (245)", "Supported (24)"]]
    for arm, label in ARMS.items():
        grades = score["arms"][arm]
        counts = [sum(c["arms"][arm]["exact"] for c in cases)]
        counts += [sum(n["arms"][arm][field] for n in notes) for field in ("spell_ok", "rhyme_ok", "both")]
        subset = [v for v in votes if key["mapping"][v["id"]]["arm"] == arm]
        require(len(subset) == 24, "Wrong number of masked votes")
        counts.append(sum(v["whole_supported"] for v in subset))
        require(counts == [grades["exact"]["referenced"], grades["spelling"].get("correct", 0),
                           grades["division"].get("correct", 0), grades["both"], reading["counts"][arm]["whole_supported"]],
                "Per-clause or masked counts differ")
        table.append([label, *map(str, counts)])

    gain = next(c for c in cases if c["arms"]["learned"]["exact"] and not c["arms"]["prior"]["exact"])
    loss = any(c["arms"]["prior"]["exact"] and not c["arms"]["learned"]["exact"] for c in cases)
    failure = next(c for c in cases if c["references"] and not c["arms"]["learned"]["exact"])
    change = next(c for c in cases if c["exchanged_changes"]["output"])
    require(gain["arms"]["learned"]["novel"] and not loss and failure["id"] == change["id"], "Selections differ")
    labels = [["a   What agrees with the edition and what the reviewer credited", 4, 0, 648, 22, 17, "heading"],
              ["b   First complete gain over the earlier writer", 4, 230, 648, 22, 17, "heading"],
              ["c   First linked clause and first response changed by exchange", 4, 329, 648, 22, 17, "heading"]]
    details, blobs = [], []
    with ZipFile(PUBLIC / "specimens.zip") as specimens, ZipFile(PUBLIC / "pixels.zip") as primary:
        for name, case, positions in (
            ("first_gain", gain, [
                ("source", "Clause", 4, 260, .78), ("field", "Spelling", 100, 260, .78),
                ("prior", "Earlier writer", 186, 260, .83), ("learned", "Program · matches edition", 405, 260, .90)]),
            ("first_exchange_change", failure, [
                ("source", "Clause", 4, 360, .78), ("field", "Spelling", 100, 360, .78),
                ("learned", "Program", 186, 360, .84), ("slot_swap", "Exchange copy only", 421, 360, .84),
                ("reference_0", "Edition's note", 4, 424, .89)]),
        ):
            spec = score["specimens"][name]
            require(case["id"] == spec["id"], "Specimen order differs")
            for role, label, x, y, scale in positions:
                item = spec["images"][role]
                data = specimens.read(item["member"])
                require(sha(data) == item["sha256"], "Specimen bytes differ")
                if role != "reference_0":
                    require(data == primary.read(sha(data) + ".png"), "Output differs from primary archive")
                with Image.open(BytesIO(data)) as im:
                    w, h = im.size
                labels.append([label, x, y, 240 if x > 140 else 95, 18, 13, "axis"])
                details.append(dict(case=case["id"],label=role,member=item["member"],display_sha256=sha(data),
                                    original_size=[w,h],box_css=[x,y+23,w*scale,h*scale]))
                blobs.append(data)
    return dict(file=NAME, score=file_hash(PUBLIC / "score.json"), freeze=score["freeze"],
                reading=file_hash(REVIEW / "reading.json"), archive=score["files"]["specimens.zip"],
                recount=file_hash(PUBLIC / "pixel_recount.json"), ballot=reading["ballot_sha256"], table=table,
                details=details, layout=dict(width=656,height=480,labels=labels,
                    table=dict(x=4,y=29,height=180,columns=COLUMNS,size=12)),
                notes="Complete original clause, field and answer PNGs and separately rendered edition note. "
                      "Shuowen Jiezi and Duan Yucai, Shuowen Jiezi Zhu, CJKVI transcription."), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=COLUMNS, left=4, numeric_y=(25,165))
    if build:
        with TemporaryDirectory(prefix="ilm-duan-program-plate-") as temp:
            stage = Path(temp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(read(RECEIPT) == record, "Program figure receipt differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
