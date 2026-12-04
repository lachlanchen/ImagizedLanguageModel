"""Show two scored definitions and a recorded commitment on the word canvas."""
from argparse import ArgumentParser
from zipfile import ZipFile

from scripts.figure_definition_count import EVIDENCE
from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha

ASSESSMENT = EVIDENCE / "masked_count_definition_assessment"
RELEASE = EVIDENCE / "masked_count_definition"
TRACE = EVIDENCE / "masked_count_right_context"
RECEIPT = ROOT / "publication/ilm-nature/evidence/masked_count_definition_figure.json"
NAME = "Filling_a_pictured_definition_in_confidence_order"


def material():
    result = read(ASSESSMENT / "result.json")
    recount = read(ASSESSMENT / "recount.json")
    freeze = read(RELEASE / "freeze.json")
    trace = read(TRACE / "result.json")
    require(file_hash(ASSESSMENT / "result.json") == recount["result"], "Score recount differs")
    require(file_hash(RELEASE / "freeze.json") == trace["freeze_sha256"] == result["native"], "Freeze differs")
    for root, files in ((RELEASE, freeze["files"]), (ASSESSMENT, result["files"])):
        for name, expected in files.items():
            require(file_hash(root / name) == expected, f"Bound file differs: {name}")
    specimens = read(ASSESSMENT / "specimens.json")["primary"]["test"]
    rows = {r["id"]: r for r in ledger(RELEASE / "emissions.jsonl.gz")}
    arms = ("infill", "left", "autoregressive")
    table = [["Split and reviewer", "Verified", "Confidence first", "Leftmost first", "Autoregressive"]]
    for split, reviewer, title in (("dev", "primary", "Dev · both"), ("test", "primary", "Test · first"),
                                   ("test", "secondary", "Test · second")):
        votes = result["reviewers"][reviewer]["splits"][split]["arms"]
        counts = [votes[arm]["stopped_whole"] for arm in arms]
        n = sum(votes["infill"]["visible"].values())
        require(counts == [recount["whole"][reviewer][split][arm] for arm in arms], "Whole counts differ")
        table.append([title, str(n), *map(str, counts)])
    require(recount["whole"]["primary"]["dev"] == recount["whole"]["secondary"]["dev"],
            "Development ratings differ")
    record = dict(file=NAME, score=recount["result"], freeze=result["native"], trace=file_hash(TRACE / "result.json"),
                  details=[], cases=[], table=table, layout=dict(width=656, height=407, labels=[],
                  table=dict(x=4, y=26, height=95, columns=[146,73,151,130,148], size=13)),
                  notes="Source morphology from English Wiktionary via Kaikki. Visible base definitions from "
                        "Princeton WordNet 3.0. The pictures show native inputs, outputs and actual intermediate "
                        "states. Intermediate spacing uses the widths of completed words for display.")
    blobs = []
    label(record, "a   Complete definitions for headwords absent from WordNet", 4, 0, True)
    label(record, "b   First paired gain and loss on test", 4, 131, True)
    with ZipFile(RELEASE / "pixels.zip") as archive:
        for key, control, title, control_title, x in (
            ("first_gain_vs_autoregressive", "autoregressive", "overdoubting", "Autoregressive", 4),
            ("first_loss_vs_left", "left", "walkwayed", "Leftmost first", 338),
        ):
            case = specimens[key]
            require(case["fields"]["head"] == title, "Registered specimen differs")
            row = rows[case["id"]]
            record["cases"].append(dict(selection=key, id=case["id"], head=title, rank=case["rank"]))
            label(record, title + " · four-field input", x, 157)
            for role, y, scale in (("source", 179, .67), ("infill", 265, .70), (control, 308, .70)):
                digest = row["source"] if role == "source" else row["arms"][role]["png"]
                expected = case["source"] if role == "source" else case["answers"][role]["png"]
                raw = archive.read(digest + ".png")
                require(sha(raw) == digest == expected, "Displayed source or answer differs")
                if role != "source":
                    label(record, "Confidence first" if role == "infill" else control_title, x, y-19)
                place_png(record["details"], blobs, case["id"], role, digest+".png", raw, x, y, scale)

        first = trace["first_change"]["dev"]
        row = rows[first["id"]]
        event = first["event"]
        require(event["right_seen"] and event["changed"] and first["answer"] == row["arms"]["infill"]["png"],
                "First right-neighbour change differs")
        label(record, "c   First development choice changed by masking the right-hand word", 4, 338, True)
        for name, title, x in (("before.png", "Before the choice", 4), ("after.png", "After the choice", 338)):
            label(record, title, x, 365)
            raw = (TRACE / "dev" / name).read_bytes()
            require(sha(raw) == first["images"][name], "Intermediate canvas differs")
            place_png(record["details"], blobs, first["id"], title, "dev/"+name, raw, x, 385, .78)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (20, 98), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
