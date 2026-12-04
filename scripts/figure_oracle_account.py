"""Show where sign context helped and hurt on original Huadong strips."""

from argparse import ArgumentParser
from gzip import open as gzip_open
from io import BytesIO
import json

from PIL import Image

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha


EVIDENCE = ROOT / "references/evidence"
ASSESS = EVIDENCE / "oracle_account_assessment"
NATIVE = EVIDENCE / "oracle_account_reading"
MODEL = ROOT / "models/oracle_account_reader"
RECEIPT = ROOT / "publication/ilm-nature/evidence/oracle_account_figure.json"
NAME = "Reading_signs_in_Heji_and_Huadong_accounts"
METHODS = ("context", "optical", "bag", "reverse")


def material():
    result = read(ASSESS / "result.json")
    recount = read(ASSESS / "recount.json")
    freeze = read(NATIVE / "freeze.json")
    require(file_hash(ASSESS / "result.json") == recount["result_sha256"] and
            file_hash(NATIVE / "freeze.json") == result["freeze_sha256"], "Score binding differs")
    for file, digest in result["files"].items():
        require(file_hash(ASSESS / file) == digest, "Judgment ledger differs")
    table = [["Pictured signs", "Sites", "Context", "Optical", "Order-free", "Reverse"]]
    for corpus, views in result["splits"].items():
        for view, scored in views.items():
            verified = recount["counts"][corpus][view]
            n = scored["counts"]["eligible"]
            totals = [scored["methods"][arm]["correct"] for arm in METHODS]
            require(n == verified["sites"] and totals == [verified["correct"][arm] for arm in METHODS],
                    "Independent site counts differ")
            table.append([corpus.title() + (" hand copy" if view == "facsimile" else " rubbing"),
                          str(n), *map(str, totals)])
    record = dict(file=NAME, table=table, details=[], cases=[], score=recount["result_sha256"],
                  recount=file_hash(ASSESS / "recount.json"), freeze=result["freeze_sha256"],
                  layout=dict(width=656, height=365, labels=[],
                              table=dict(x=4, y=27, height=112, columns=[161,79,100,100,112,96], size=14)),
                  notes="Original KLOBIP/OBIMD canonical hand-copy and rubbing strips, CC BY 4.0. "
                        "The triangle points to the measured position. The sign text gives the attested "
                        "training reading of each predicted editorial sign ID.")
    label(record, "a   Correct editorial sign identities at pictured positions", 4, 0, True)
    label(record, "b   First Huadong gain", 4, 165, True)
    label(record, "c   First Huadong loss", 338, 165, True)
    file = "huadong.emissions.jsonl.gz"
    require(file_hash(NATIVE / file) == freeze["files"][file], "Emission archive differs")
    emitted = {r["id"]:r for r in ledger(NATIVE / file)}
    judgments = {(r["id"],r["view"]):r for r in ledger(ASSESS / "huadong.judgments.jsonl.gz")}
    require(file_hash(MODEL / "labels.json.gz") == read(MODEL / "fit.json")["files"]["labels.json.gz"],
            "Sign inventory differs")
    with gzip_open(MODEL / "labels.json.gz", "rt") as f:
        readings = {row["id"]:row["readings"] for row in json.load(f)}
    blobs = []
    for row_no, view in enumerate(("facsimile","rubbing")):
        for col_no, kind in enumerate(("gain","loss")):
            site = result["splits"]["huadong"][view]["first_context_vs_optical"][kind]
            ident, pos = site["id"], site["position"]
            row = judgments[ident, view]
            path = ROOT / site["strip"]
            data = path.read_bytes()
            require(sha(data) == row["source"] == emitted[ident]["views"][view]["source"],
                    "Original strip differs")
            require(site["gold"] == row["edition"][pos] and
                    all(site["predictions"][m] == row["methods"][m]["ids"][pos] for m in METHODS),
                    "Predictions differ at selected site")
            x, y = 4 + 334*col_no, 195 + 86*row_no
            title = "Hand copy" if view == "facsimile" else "Rubbing"
            label(record, f"{title}  {ident}   ·   sign {pos+1}", x, y, False)
            with Image.open(BytesIO(data)) as im:
                require(im.size == (64*len(row["edition"]),64), "Strip geometry differs")
            scale = 22/64
            place_png(record["details"], blobs, ident, view, site["strip"], data, x, y+20, scale)
            label(record, "▲", x + pos*22 + 4, y+41)
            left = x
            values = [site["gold"], site["predictions"]["context"], site["predictions"]["optical"]]
            for heading, sign, width in zip(("Edition","Context","Optical"), values,(99,106,99), strict=True):
                label(record, heading, left, y+59)
                require(len(readings[sign]) == 1, "Displayed sign has ambiguous training readings")
                character = readings[sign][0][0]
                record["layout"]["labels"].append([character, left+55, y+56, 25, 22, 16, "note","HanaMinA"])
                left += width
            record["cases"].append(dict(view=view,kind=kind,id=ident,position=pos,source=sha(data),sign_ids=values))
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (18, 109), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
