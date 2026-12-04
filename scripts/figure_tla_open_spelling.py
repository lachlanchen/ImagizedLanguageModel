"""Pair the registered first lemma decisions with their complete native Egyptian inputs."""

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
ASSESS = EVIDENCE / "tla_open_form_assessment"
NATIVE = EVIDENCE / "tla_open_form_reading"
NAME = "Reading_unseen_Egyptian_spellings"
RECEIPT = ROOT / "publication/ilm-nature/evidence/tla_open_spelling_figure.json"


def material():
    result = read(ASSESS / "result.json")
    recount = read(ASSESS / "recount.json")
    frozen = read(NATIVE / "freeze.json")
    require(file_hash(ASSESS / "result.json") == recount["result_sha256"], "Score changed")
    require(file_hash(NATIVE / "freeze.json") == result["freeze_sha256"], "Native release changed")
    for folder, files in ((NATIVE, frozen["files"]), (ASSESS, result["files"])):
        for name, digest in files.items():
            require(file_hash(folder / name) == digest, "Changed evidence file " + name)
    table = [["Unseen spellings", "Ordered", "Nearest", "Bag", "Context only", "Frequency"]]
    record = dict(file=NAME, score=recount["result_sha256"], freeze=result["freeze_sha256"],
                  archive=result["files"]["specimens.zip"], recount=file_hash(ASSESS / "recount.json"),
                  details=[], specimens=[], table=table, layout=dict(width=656, height=389, labels=[],
                  table=dict(x=4, y=27, height=66, columns=[174,88,84,70,122,110], size=14)),
                  notes="Complete line at left and exact focal word at right. Returned lemma and dictionary wording "
                        "are model records. TLA, BBAW and SAW, Earlier Egyptian v18, CC BY-SA 4.0.")
    label(record, "a   Edition lemma recovered on an unseen spelling", 4, 0, True)
    cases = read(ASSESS / "specimens.json")
    scores = ledger(ASSESS / "scores.jsonl.gz")
    blobs = []
    with ZipFile(ASSESS / "specimens.zip") as specimens, ZipFile(NATIVE / "pixels.zip") as pixels:
        for split, display, letter, top in (("dev", "Development", "b", 105), ("test", "Test", "c", 251)):
            counts = result["splits"][split]["counts"]["unseen"]
            table.append([f"{display} ({counts['backoff']['words']})",
                          *[str(counts[a]["lemma_id"]) for a in ("backoff", "nearest", "bag", "context_only", "frequency")]])
            rows = [row for row in scores if row["split"] == split and row["oov"]]
            require(len(rows) == counts["backoff"]["words"], "Unseen denominator differs")
            native = {r["id"]: r for r in ledger(NATIVE / (split + ".emissions.jsonl.gz"))}
            label(record, f"{letter}   {display} · first correct and first incorrect readings", 4, top, True)
            for i, kind in enumerate(("correct", "incorrect")):
                case = cases[split][kind]
                first = next(r for r in rows if r["arms"]["backoff"]["hits"]["lemma_id"] == (i == 0))
                require(first["id"] == case["word_id"], "Registered specimen order differs")
                line = native[case["line_id"]]
                word = next(w for w in line["words"] if w["id"] == first["id"])
                arm = word["arms"]["backoff"]
                require(arm == case["arms"]["backoff"] and first["gold"] == case["gold"], "Analysis differs")
                predicted = arm["predicted"]["lemma_id"]
                wording = " / ".join(arm["dictionary"]["wording"])
                gold = first["gold"]["lemma_id"]
                row = case["line_id"].rsplit(":", 1)[1]
                label_y = top + 28 + i * 53
                label(record, f"Row {row}  ·  Reader {predicted}  ·  Edition {gold}  ·  {wording}", 4, label_y)
                for role, digest, x, maximum, scale in (
                    ("Complete line", line["source"], 4, 483, .76),
                    ("Focal word", word["focal_png"], 502, 146, .76),
                ):
                    member = digest + ".png"
                    raw = specimens.read(member)
                    require(raw == pixels.read(member) and sha(raw) == digest, "Original PNG differs")
                    with Image.open(BytesIO(raw)) as im:
                        width = im.width
                    place_png(record["details"], blobs, first["id"], role, member, raw,
                              x, label_y + 20, min(scale, maximum / width))
                record["specimens"].append(dict(split=split, role=kind, id=first["id"], predicted=predicted,
                                                edition=gold, wording=wording, dictionary_status=arm["dictionary"]["status"],
                                                focal_cells=[word["start"], word["end"]]))
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (19, 75), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
