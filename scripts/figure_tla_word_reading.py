"""Show authenticated contextual lemma decisions beside the original Egyptian ink."""

from argparse import ArgumentParser
import gzip
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
REVIEW = EVIDENCE / "tla_word_reading_assessment"
WRITER = EVIDENCE / "tla_word_reading"
NAME = "Reading_identical_Egyptian_word_images_in_context"
RECEIPT = EV / "tla_word_reading_figure.json"
ARMS = ("context", "focal", "majority", "exchanged")


def ledger(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def material():
    result = read(REVIEW / "result.json")
    verified = read(REVIEW / "recount.json")
    index = read(REVIEW / "contrast_specimens.json")
    freeze = read(WRITER / "freeze.json")
    require(file_hash(REVIEW / "result.json") == verified["result_sha256"] == index["result_sha256"],
            "Independent scores differ")
    require(result["freeze_sha256"] == file_hash(WRITER / "freeze.json"), "Emission freeze differs")
    for folder, files in ((WRITER, freeze["files"]), (REVIEW, result["files"])):
        for name, digest in files.items():
            require(file_hash(folder / name) == digest, "Evidence differs: " + name)
    require(file_hash(REVIEW / "contrast_specimens.zip") == index["archive_sha256"], "Specimens differ")
    shared = result["strata"]["shared_ambiguous"]["fields"]["lemma_id"]
    pairs = result["contrast"]["all"]
    table = [
        ["Editorial IDs recovered", "Context", "Focal", "Majority", "Exchange"],
        [f"Words ({shared['context']['eligible']})", *[str(shared[a]["correct"]) for a in ARMS]],
        [f"Both readings ({pairs['pairs']} pairs)",
         *[str(pairs["counts"][a].get("2", 0)) for a in ("context", "focal", "majority", "pair_swap")]],
    ]
    record = dict(file=NAME, score=index["result_sha256"], freeze=result["freeze_sha256"],
                  archive=index["archive_sha256"], verification=file_hash(REVIEW / "recount.json"),
                  details=[], specimens=[], table=table, layout=dict(width=656,height=367,labels=[],
                  table=dict(x=4,y=29,height=66,columns=[260,97,91,98,102],size=14)),
                  notes="Authenticated source and focal PNGs. Each line excerpt includes up to two words "
                        "on either side of the focal word. IDs and probabilities are transcribed from "
                        "the archived native analysis. TLA, BBAW and SAW, CC BY-SA 4.0.")
    label(record, "a   Which editorial lemma fits the pictured context?", 4, 0, True)
    emissions = {r["id"]: r for r in ledger(WRITER / "emissions.jsonl.gz")}
    contrasts = ledger(REVIEW / "contrast.jsonl.gz")
    blobs = []
    with ZipFile(REVIEW / "contrast_specimens.zip") as chosen, ZipFile(WRITER / "pixels.zip") as native:
        for group, complete, top, title in (
            ("first_both", True, 111, "b   The same spelling yields the two attested readings"),
            ("first_not_both", False, 241, "c   The same spelling yields one reading twice"),
        ):
            example = index["examples"][group]
            first = next(r for r in contrasts if (r["correct_members"]["context"] == 2) == complete)
            require(first == example["pair"], "First contrast differs")
            label(record, title, 4, top, True)
            for x, heading in ((4,"Sentence excerpt"), (308,"Focal ink"), (372,"Reader ID"),
                               (474,"Probability"), (577,"Edition ID")):
                label(record, heading, x, top+26)
            for j, case in enumerate(example["cases"]):
                words = emissions[case["line"]]["words"]
                pos = next(i for i,w in enumerate(words) if w["id"] == case["id"])
                word = words[pos]
                arm = word["arms"]["context"]
                require(arm == case["words"]["context"] and word["form_sha256"] == first["form"],
                        "Predictions do not match the sealed analysis")
                y = top + 51 + j*33
                lo = words[max(0,pos-2)]["start"]
                hi = words[min(len(words)-1,pos+2)]["end"]
                for role, x in (("source", 4), ("focal", 308)):
                    member = case["members"][role]
                    raw = chosen.read(member)
                    require(sha(raw)==case[role] and native.read(case[role]+".png")==raw,
                            "Native input differs")
                    display = raw
                    if role=="source":
                        with Image.open(BytesIO(raw)) as im:
                            window=im.crop((32*lo, 0, 32*hi, 32))
                            crop=BytesIO()
                            window.save(crop,format="PNG")
                            display=crop.getvalue()
                    place_png(record["details"], blobs, case["id"], role, member, display, x, y, .60)
                    record["details"][-1].update(original_png=sha(raw),
                                                source_cells=[lo,hi] if role=="source" else None)
                lemma, prob = arm["marginals"]["lemma_id"][0]
                require(lemma == case["arms"]["context"]["lemma_id"], "Marginal ID differs")
                target = case["target"]["lemma_id"]
                for x,value in ((372,lemma),(474,f"{prob:.3f}"),(577,target)):
                    label(record, value, x, y+1)
                record["specimens"].append(dict(group=group,id=case["id"],reader=lemma,probability=prob,
                                                 edition=target,source_cells=[lo,hi],
                                                 focal_cells=[word["start"],word["end"]]))
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (19, 75), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
