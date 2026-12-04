"""Trace the free-opening result and its paired examples to the original seal and reply images."""

from argparse import ArgumentParser
from io import BytesIO
from zipfile import ZipFile

from PIL import Image

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_seal_gloss import clause_label
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
ASSESSMENT = EVIDENCE / "seal_radical_assessment"
NATIVE = EVIDENCE / "seal_radical_reading"
NAME = "Writing_Xus_opening_from_a_seal_radical"
RECEIPT = ROOT / "publication/ilm-nature/evidence/seal_radical_figure.json"
ARMS = ("radical", "direct", "nearest", "prior")


def material():
    result = read(ASSESSMENT / "result.json")
    recount = read(ASSESSMENT / "recount.json")
    numeric = read(ASSESSMENT / "numerical.json")
    freeze = read(NATIVE / "freeze.json")
    require(recount["result"] == file_hash(ASSESSMENT / "result.json"), "Independent recount differs")
    require(result["native"] == recount["native"] == file_hash(NATIVE / "freeze.json"), "Freeze differs")
    for folder, files in ((ASSESSMENT, result["files"]), (NATIVE, freeze["files"])):
        for name, digest in files.items():
            require(file_hash(folder / name) == digest, f"Source or score differs: {name}")

    votes = ledger(ASSESSMENT / "judgments.jsonl.gz")
    primary = result["reviewers"]["primary"]["splits"]
    table = [["Outcome and cohort", "Radical", "Neighbour vote", "Nearest", "Prior"]]
    for split, title in (("dev", "Dev."), ("test", "Test")):
        n = primary[split]["arms"]["radical"]["n"]
        counts = []
        for arm in ARMS:
            totals = [sum(row["stopped_whole"] for row in votes if
                          (row["split"], row["reviewer"], row["arm"]) == (split, reader, arm))
                      for reader in ("primary", "secondary")]
            require(totals[0] == totals[1] == primary[split]["arms"][arm]["stopped_whole"],
                    "Whole-meaning votes differ")
            counts.append(str(totals[0]))
        table.append([f"Whole meaning · {title} ({n})", *counts])
    for split, title in (("dev", "Dev."), ("test", "Test")):
        counts = numeric["splits"][split]["arms"]
        table.append([f"Exact wording · {title} ({freeze['counts'][split]})",
                      *[str(counts[arm]["exact"]) for arm in ARMS]])

    record = dict(file=NAME, score=recount["result"], freeze=result["native"],
                  recount=file_hash(ASSESSMENT / "recount.json"), numerical=file_hash(ASSESSMENT / "numerical.json"),
                  details=[], specimens=[], table=table, layout=dict(width=656, height=452, labels=[],
                  table=dict(x=4, y=25, height=112, columns=[237,84,142,93,92], size=14)),
                  notes="Source photographs from the 1873 Chen Changzhi edition, Kyoto University, "
                        "Tohogaku Digital Library and CODH (CC BY-SA 4.0). The Xu entry is transcribed; "
                        "the three rows of output images are the complete original 32-pixel-cell strips.")
    label(record, "a   Complete meanings and exact opening clauses", 4, 0, True)
    label(record, "b   What did the writer infer from the seal?", 4, 160, True)
    for name, y in (("Seal crop", 235), ("Xu entry", 282), ("Radical", 319),
                    ("Neighbour vote", 369), ("Nearest", 420)):
        label(record, name, 4, y)

    first_error = min((r for r in votes if r["reviewer"] == "primary" and r["split"] == "dev"
                       and r["arm"] == "radical" and r["gold_radical"] == r["radical_top1"]
                       and not r["stopped_whole"]), key=lambda r: r["ordinal"])
    cases = [(primary["dev"]["examples"]["gain_vs_nearest"][0], "Dev. gain", 201),
             (primary["test"]["examples"]["gain_vs_nearest"][0], "Test gain", 368),
             (first_error, "Correct radical, wrong gloss", 537)]
    blobs = []
    for case, title, center in cases:
        split = case["split"]
        rid = case["id"]
        answers = {r["arm"]: r for r in votes if r["id"] == rid and r["reviewer"] == "primary"}
        native = next(r for r in ledger(NATIVE / f"{split}.emissions.jsonl.gz") if r["id"] == rid)
        require(native["source"] == case["source"], "Seal digest differs")
        label(record, title, center-(len(title)*3.05), 189)
        clause_label(record, case["head"], case["opening"], center, 280)
        record["specimens"].append(dict(id=rid, ordinal=case["ordinal"], selection=title,
                                        head=case["head"], opening=case["opening"], radical=case["gold_radical"],
                                        answers={a: answers[a]["answer"] for a in ARMS}))
        with ZipFile(NATIVE / f"{split}.pixels.zip") as archive:
            for role, y, box_height in (("source", 212, 62), ("radical", 313, 35),
                                        ("direct", 364, 35), ("nearest", 415, 35)):
                if role == "source":
                    member = native["source"] + ".jpg"
                else:
                    arm = native["arms"][role]
                    require(arm["gloss"] == answers[role]["answer"] and arm["png"] == answers[role]["png"],
                            "Reviewed answer differs from native emission")
                    member = arm["png"] + ".png"
                raw = archive.read(member)
                require(sha(raw) == member.split(".")[0], "Displayed bytes differ from their address")
                with Image.open(BytesIO(raw)) as image:
                    width, height = image.size
                scale = min(148 / width, box_height / height)
                place_png(record["details"], blobs, rid, role, member, raw, center-width*scale/2,
                          y+(box_height-height*scale)/2, scale)
                if role == "source":
                    record["details"][-1]["content_type"] = "image/jpeg"
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (19, 103), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
