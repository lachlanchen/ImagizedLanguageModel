"""Publish native dictionary reply excerpts from the terminal transfer assessment."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_opening_choice import file_hash
from scripts.figure_paired_word_binding import raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

PUBLIC = ROOT / "references/evidence/discofuse_dictionary_transfer/scoring.json"
EXAMPLES = EV / "dictionary_transfer_examples"
RECEIPT = EV / "dictionary_transfer_article_figure.json"
FIGURE = "Transferring_the_Wikipedia_writer_to_dictionary_pages"
ARMS = ("reader", "ordinary", "paired")
CASES = {"origin/002": "savanna-la-mar", "natural-edits/00/natural": "caine-natural",
         "natural-edits/00/hypothetical": "caine-hypothetical"}


def inputs(case):
    if case.startswith("origin/"):
        return "visual_boundary_origins", case + "/page.png", "question.png", case + "/reader.png"
    family = case.removeprefix("natural-edits/")
    return "grounded_ink_pages", "inputs/" + family + ".png", "inputs/question.png", "outputs/" + family + "/reader.png"


def collect(folder):
    """Compare every named answer to its masked version and both writers' input to the archived reader."""
    public = read(PUBLIC)
    scored = folder / "scoring/result.json"
    require(file_hash(scored) == public["private_score_sha256"] ==
            "6732ca83b46e2999bba4191620848ab86b2c8f5f900df79020b8db6fea9d9893", "Wrong frozen assessment")
    result = read(scored)
    for k in ("counts", "pairs", "weights", "packet_sha256", "thresholds", "verdict_sha256"):
        require(result[k] == public[k], "Public and private scores differ")
    for name, digest in result["packet_sha256"].items():
        require(file_hash(folder / name) == digest, "Transfer packet differs")
    for name, digest in result["sources"].items():
        require(file_hash(EV / (name + ".zip")) == digest, "Archived reader input differs")
    emissions = read(folder / "emissions.json")
    require(len(emissions["ledger"]) == 144, "Incomplete emission ledger")
    with ZipFile(folder / "answers.zip") as named, ZipFile(folder / "review.zip") as masked:
        for row in emissions["ledger"]:
            case, arm, code = row["case"], row["arm"], row["review"]
            spec = public["cases"][case]
            score = spec["arms"][arm]
            require(score["id"] == code, "Masked identifier differs")
            image = named.read(f"{case}/{arm}.png")
            require(sha(image) == row["pixels_file_sha256"] == score["answer_sha256"] and
                    image == masked.read(code + "/answer.png"), "Named and masked ink differ")
            name, src, question, reader = inputs(case)
            with ZipFile(EV / (name + ".zip")) as previous:
                for key, member in (("source", src), ("question", question)):
                    raw = previous.read(member)
                    require(raw == masked.read(f"{code}/{key}.png") and sha(raw) == spec[key + "_sha256"],
                            "Assessment page differs")
                require(previous.read(reader) == named.read(f"{case}/reader.png"), "Model input differs")
            if arm != "reader":
                require(not row["trace"]["stopped"] and row["trace"]["steps"] == 100,
                        "Decoder termination differs")
            if case in CASES and arm in ("reader", "paired"):
                dest = EXAMPLES / CASES[case] / (arm + ".png")
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(image)


def material():
    result = read(PUBLIC)
    cases = result["cases"]
    origins = sorted(c for c in cases if cases[c]["panel"] == "origins24")
    def named(case, arm):
        return cases[case]["arms"][arm]["grounded"]
    first_loss = next(c for c in origins if named(c, "reader") and not named(c, "paired"))
    first_pair = next(f for f in result["pairs"]["paired"]["families"] if f["both_preserved"])
    require(first_loss == "origin/002" and first_pair["index"] == 0, "Ordered selections differ")
    for case, location in CASES.items():
        for arm in ("reader", "paired"):
            require(file_hash(EXAMPLES / location / (arm + ".png")) == cases[case]["arms"][arm]["answer_sha256"],
                    "Original answer differs")
    counts = result["counts"]
    rows = [["Outcome", "Cases", "Reader", "Ordinary", "Paired"]]
    for label, panel in (("Naming fact, first origins", "origins24"), ("Naming fact, further entries", "natural"),
                         ("Naming fact, hypothetical entries", "hypothetical")):
        rows.append([label, str(counts["reader"][panel]["scheduled"]),
                     *[str(counts[a][panel]["naming_fact"]) for a in ARMS]])
    pairs = result["pairs"]
    rows.append(["Edited fact on both versions", str(pairs["reader"]["counts"]["all"]["scheduled"]),
                 *[str(pairs[a]["counts"]["all"]["both_preserved"]) for a in ARMS]])
    rows.append(["Complete two-sentence explanation", str(len(cases)),
                 *[str(sum(panel["complete"] for panel in counts[a].values())) for a in ARMS]])
    labels = [
        ["a   From the same pictured passage", 4, 0, 645, 23, 17, "heading"],
        ["b   Savanna-la-Mar", 4, 192, 645, 22, 17, "heading"],
        ["Reader’s selected passage, also the input to both writers", 4, 221, 645, 17, 13, "axis"],
        ["Paired writer, lines 3–4", 4, 285, 645, 17, 13, "axis"],
        ["c   A qualification in the derivation of -caine", 4, 357, 645, 23, 17, "heading"],
        ["Paired writer on the natural entry, opening two lines", 4, 386, 645, 17, 13, "axis"],
        ["Paired writer on the hypothetical entry, opening two lines", 4, 451, 645, 17, 13, "axis"],
    ]
    table = dict(x=4, y=29, height=149, columns=[282, 72, 87, 98, 103], size=13)
    details, blobs = [], []
    for case, arm, first, end, y in [
        ("origin/002", "reader", 0, 2, 242), ("origin/002", "paired", 2, 4, 306),
        ("natural-edits/00/natural", "paired", 0, 2, 407),
        ("natural-edits/00/hypothetical", "paired", 0, 2, 472),
    ]:
        data = (EXAMPLES / CASES[case] / (arm + ".png")).read_bytes()
        with Image.open(BytesIO(data)) as im:
            rect = [0, first * 32, im.width, end * 32]
            require(rect[3] <= im.height and im.mode == "L", "Row outside native image")
            if arm == "reader":
                require(rect[3] == im.height, "Reader excerpt must be the whole input")
            strip = compact_rows(raw_png(im.crop(rect)))
            blob = raw_png(strip)
            scale = min(1, 634 / strip.width, 39 / strip.height)
            details.append(dict(case=case, label=arm, member=f"{case}/{arm}.png", original_sha256=sha(data),
                                original_size=list(im.size), source_rectangle=rect, display_sha256=sha(blob),
                                box_css=[4, y, strip.width * scale, strip.height * scale]))
            blobs.append(blob)
    return dict(file=FIGURE, scoring=file_hash(PUBLIC), frozen_result=result["private_score_sha256"],
                archive=result["packet_sha256"]["answers.zip"], masked=result["packet_sha256"]["review.zip"],
                table=rows, details=details, layout=dict(width=656, height=522, labels=labels, table=table),
                notes="Wiktionary contributors, CC BY-SA 4.0, via Wiktextract and Kaikki. "
                      "The hypothetical -caine entry alters the qualification. Generated replies retain original "
                      "ink. Only white space was reduced in display. Row and crop coordinates are in the figure receipt."), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=(34, 136))
    if build:
        with TemporaryDirectory(prefix="ilm-dictionary-transfer-") as tmp:
            stage = Path(tmp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (FIGURE + ext), FIG / (FIGURE + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(RECEIPT), "Published figure differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Check the private freeze and recover the displayed original files")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    publish(not args.verify)
