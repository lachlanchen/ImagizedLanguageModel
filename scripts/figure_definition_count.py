"""Show complete definitions, paired controls and their original four-field input."""
from argparse import ArgumentParser
from zipfile import ZipFile

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha


EVIDENCE = ROOT / "references/evidence"
ASSESSMENT = EVIDENCE / "definition_count_assessment"
WRITER = EVIDENCE / "definition_count_writer"
RECEIPT = ROOT / "publication/ilm-nature/evidence/definition_count_figure.json"
NAME = "Writing_an_English_definition_from_a_pictured_derivative"
ARMS = ("ordered", "bag", "exchanged", "plain", "base")


def material():
    result = read(ASSESSMENT / "result.json")
    recount = read(ASSESSMENT / "recount.json")
    cases = read(ASSESSMENT / "specimens.json")["primary"]
    freeze = read(WRITER / "freeze.json")
    require(recount["result"] == file_hash(ASSESSMENT / "result.json"), "Independent score differs")
    require(result["native"] == file_hash(WRITER / "freeze.json") == recount["native"], "Release differs")
    for name, digest in freeze["files"].items():
        require(file_hash(WRITER / name) == digest, "Frozen writer file differs: " + name)
    for name in ("judgments.jsonl.gz", "scores.jsonl.gz"):
        require(file_hash(ASSESSMENT / name) == result["files"][name], "Score ledger differs: " + name)
    grades = ledger(ASSESSMENT / "judgments.jsonl.gz")
    scores = ledger(ASSESSMENT / "scores.jsonl.gz")
    record = dict(file=NAME, score=recount["result"], freeze=result["native"], cases=[], details=[],
                  table=[["Split", "Families", "Ordered", "Bag", "Exchanged", "No gloss", "Base copy"]],
                  layout=dict(width=656, height=429, labels=[],
                              table=dict(x=4, y=27, height=81, columns=[80,90,96,64,119,96,103], size=14)),
                  notes="Source morphology: English Wiktionary contributors via Kaikki (CC BY-SA 4.0). Base "
                        "definitions and reference senses: Princeton WordNet 3.0. Original native source and "
                        "complete answer PNGs come from the frozen count-writer archives.")
    blobs = []
    label(record, "a   Complete, naturally ended definitions", 4, 0, True)
    label(record, "b   First complete definition and first miss in each split", 4, 123, True)
    label(record, "Test input · head, base, affix, base gloss", 4, 153)
    label(record, "Test · toeless", 343, 153)
    label(record, "Test · redoubtable", 343, 201)
    label(record, "Dev · atypicality", 4, 260)
    label(record, "Dev · ablactation", 4, 289)
    label(record, "c   A gain over the bag control and a loss to the no-gloss control", 4, 329, True)
    label(record, "Development · calycled", 4, 354)
    label(record, "Test · nonextant", 343, 354)
    for x, control in ((4, "Bag"), (343, "No gloss")):
        label(record, "Ordered", x, 379)
        label(record, control, x, 402)
    placements = {
        "dev": (("first_ordered_whole", "ordered", 124, 256, .76),
                ("first_ordered_failure", "ordered", 124, 285, .58),
                ("first_gain_vs_bag", "ordered", 77, 375, .75),
                ("first_gain_vs_bag", "bag", 77, 398, .75)),
        "test": (("first_ordered_whole", "source", 4, 178, .675),
                 ("first_ordered_whole", "ordered", 343, 174, .82),
                 ("first_ordered_failure", "ordered", 343, 223, .78),
                 ("first_loss_vs_plain", "ordered", 414, 375, .83),
                 ("first_loss_vs_plain", "plain", 414, 398, .83))}
    for split in ("dev", "test"):
        votes = [g for g in grades if g["split"] == split and g["reviewer"] == "primary"]
        counts = [sum(v["stopped_whole"] for v in votes if v["arm"] == arm) for arm in ARMS]
        require(len({v["group"] for v in votes}) == 16, "Family count differs")
        for reviewer in ("primary", "secondary"):
            require(counts == [recount["stopped_whole"][reviewer][split][a] for a in ARMS], "Ballot differs")
        record["table"].append([split.upper(), "16", *map(str, counts)])
        rows = {r["id"]: r for r in ledger(WRITER / (split + ".emissions.jsonl.gz"))}
        ordered_rows = sorted((r for r in scores if r["split"] == split), key=lambda r:r["ordinal"])
        whole = {(v["id_original"], v["arm"]):v["stopped_whole"] for v in votes}
        with ZipFile(WRITER / (split + ".pixels.zip")) as archive:
            for selection, arm, x, y, scale in placements[split]:
                spec = cases[split][selection]
                id_ = spec["id"]
                if selection in ("first_ordered_whole", "first_ordered_failure"):
                    first = next(r for r in ordered_rows if whole[r["id"], "ordered"] == (selection == "first_ordered_whole"))
                    require(first["id"] == id_, "First ordered result differs")
                else:
                    paired = result["reviewers"]["primary"]["splits"][split]["paired"]
                    transition, control = selection.split("_vs_")
                    require(paired[control][transition] == id_, "First paired transition differs")
                r = rows[id_]
                if arm == "source":
                    digest = r["source"]
                    require(digest == spec["source"], "Source differs")
                else:
                    answer = r["arms"][arm]
                    scored = spec["arms"][arm]["output"]
                    require(all(answer[k] == scored[k] for k in ("png","text","stop")), "Complete response differs")
                    digest = answer["png"]
                member = digest + ".png"
                data = archive.read(member)
                require(sha(data) == digest, "Archived PNG differs")
                place_png(record["details"], blobs, id_, arm, member, data, x, y, scale)
                record["cases"].append(dict(split=split, selection=selection, id=id_, role=arm, head=spec["fields"]["head"]))
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (20, 89), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
