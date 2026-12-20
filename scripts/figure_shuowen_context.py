"""Place the original seal, masked quotation and complete answers for the first losses."""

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
ASSESSMENT = EVIDENCE / "shuowen_context_assessment"
NATIVE = EVIDENCE / "shuowen_context_reading"
RECEIPT = ROOT / "publication/ilm-nature/evidence/shuowen_context_figure.json"
NAME = "Reading_a_seal_with_its_classical_quotation"
ARMS = ("ordered", "image", "exchanged", "archived")


def material():
    result = read(ASSESSMENT / "result.json")
    numerical = read(ASSESSMENT / "numerical.json")
    recount = read(ASSESSMENT / "recount.json")
    freeze = read(NATIVE / "freeze.json")
    digest = file_hash(NATIVE / "freeze.json")
    require(result["native"] == numerical["native"] == recount["native"] == digest, "Release differs")
    require(file_hash(ASSESSMENT / "numerical.json") == recount["numerical"], "Numerical recount differs")
    for folder, files in ((ASSESSMENT, result["files"]), (NATIVE, freeze["files"])):
        for name, expected in files.items():
            require(file_hash(folder / name) == expected, f"Source or score differs: {name}")

    votes = ledger(ASSESSMENT / "judgments.jsonl.gz")
    examples = read(ASSESSMENT / "examples.json")
    table = [["Task and split", "With quotation", "Image alone", "Exchanged", "Earlier writer"]]
    for split, title in (("dev", "Dev."), ("test", "Test")):
        counts = []
        for arm in ARMS:
            tally = [sum(r["stopped_whole"] for r in votes if
                         (r["reviewer"], r["split"], r["arm"]) == (reviewer, split, arm))
                     for reviewer in ("primary", "secondary")]
            total = result["reviewers"]["primary"]["splits"][split]["totals"][arm]
            require(tally[0] == tally[1] == total["stopped_whole"] and total["n"] == 16, "Ballot totals differ")
            counts.append(str(tally[0]))
        table.append([f"Whole meaning · {title} (16)", *counts])
    for split, title in (("dev", "Dev."), ("test", "Test")):
        scores = numerical["splits"][split]["primary"]["modes"]
        counts = [" / ".join(str(scores[a][field]) for field in ("correct", "tied", "wrong")) for a in ARMS]
        table.append([f"Assignment · {title} (20)", *counts])

    record = dict(file=NAME, score=file_hash(ASSESSMENT / "result.json"), numerical=recount["numerical"],
                  freeze=digest, table=table, details=[], cases=[],
                  layout=dict(width=656, height=405, labels=[],
                              table=dict(x=4, y=25, height=106, columns=[186,130,112,104,116], size=13)),
                  notes="Original CODH photographs of the 1873 Chen Changzhi edition, Kyoto University, "
                        "Tohogaku Digital Library, CC BY-SA 4.0. The quotations, edition references and "
                        "answers are modern 32-pixel character strips. All displayed images are complete.")
    label(record, "a   Free meanings and assignments of supplied openings", 4, 0, True)
    label(record, "b   First loss of a complete meaning when the quotation was supplied", 4, 153, True)
    for title, y in (("Original seal", 218), ("Masked quotation", 265), ("Edition opening", 297),
                     ("With quotation", 331), ("Image alone", 372)):
        label(record, title, 4, y)
    blobs = []
    for split, title, center in (("dev", "Development", 273), ("test", "Test", 506)):
        case, image_only = examples[f"primary/{split}/loss_vs_image"]
        v = {(r["id"], r["arm"]): r for r in votes if r["reviewer"] == "primary" and r["split"] == split}
        first = min((r for (rid, arm), r in v.items() if arm == "ordered" and not r["stopped_whole"]
                     and v[rid, "image"]["stopped_whole"]), key=lambda r: r["ordinal"])
        require(first == case and v[case["id"], "image"] == image_only, "First loss differs")
        row = next(r for r in ledger(NATIVE / f"{split}.emissions.jsonl.gz") if r["id"] == case["id"])
        label(record, title, center-len(title)*3.2, 181)
        record["cases"].append({k: case[k] for k in ("id", "ordinal", "head", "opening", "split")})
        with ZipFile(NATIVE / f"{split}.pixels.zip") as archive:
            for role, y, height in (("source", 205, 53), ("context", 263, 24), ("target_png", 294, 27),
                                    ("ordered", 327, 32), ("image", 368, 32)):
                if role in ("ordered", "image"):
                    arm = v[case["id"], role]
                    address = arm["png"]
                    require(row["arms"][role]["gloss"] == arm["gloss"] and
                            row["arms"][role]["png"] == address, "Model output differs")
                else:
                    address = case[role]
                suffix = ".jpg" if role == "source" else ".png"
                member = address + suffix
                raw = (ASSESSMENT / "specimens" / member).read_bytes()
                require(sha(raw) == address, "Specimen digest differs")
                if role != "target_png":
                    require(archive.read(member) == raw, "Original native release differs")
                with Image.open(BytesIO(raw)) as picture:
                    width, h = picture.size
                scale = min(205 / width, height / h)
                place_png(record["details"], blobs, case["id"], role, member, raw, center-width*scale/2,
                          y+(height-h*scale)/2, scale)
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
