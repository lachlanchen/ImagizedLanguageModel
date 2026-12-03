"""Place original source, no-copy and pointer images on the unfamiliar-glyph plate."""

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
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT
from scripts.figure_word_derivation import read, require, sha

PUBLIC = ROOT / "references/evidence/duan_visible_glyph"
NAME = "Writing_unfamiliar_glyphs_from_the_source"
RECEIPT = EV / "duan_visible_article_figure.json"


def place_png(details, blobs, case_id, role, member, data, x, y, scale):
    with Image.open(BytesIO(data)) as im:
        w, h = im.size
    details.append(dict(case=case_id, label=role, member=member, original_size=[w, h],
                        display_sha256=sha(data), box_css=[x, y, w*scale, h*scale]))
    blobs.append(data)


def material():
    score = read(PUBLIC / "score.json")
    verify = read(PUBLIC / "verification.json")
    freeze = read(PUBLIC / "freeze.json")
    require(file_hash(PUBLIC / "freeze.json") == score["freeze"] and
            file_hash(PUBLIC / "score.json") == verify["score_sha256"], "Pointer score differs")
    for name, digest in {**freeze["files"], "specimens.zip": verify["specimens_sha256"]}.items():
        require(file_hash(PUBLIC / name) == digest, f"Pointer archive differs: {name}")
    rows = read(PUBLIC / "emissions.json")
    arms = ("full", "no_copy", "exchanged", "global")
    table = [["Measure", "Pointer", "No copy", "Exchange", "Corpus"]]
    table.append(["Bits per reference event", *[f'{score["arms"][a]["bits_per_event"]:.3f}' for a in arms]])
    for label, field in (("Reached 256-glyph cap", "cap"), ("Unfamiliar ink in reply", "answers_with_unfamiliar"),
                         ("Exact note (999 linked clauses)", "exact")):
        counts = [score["arms"][a].get(field, 0) for a in arms]
        if field == "cap":
            require(counts == [sum(r["arms"][a]["stop"] == "cap" for r in rows) for a in arms], "Cap counts differ")
        table.append([label, *map(str, counts)])

    labels = [["a   Prediction and free writing on the same clauses", 4, 0, 648, 22, 17, "heading"],
              ["b   First pointer reply with a glyph absent from training answers", 4, 167, 648, 22, 17, "heading"],
              ["c   First reply changed by the pointer", 4, 256, 648, 22, 17, "heading"]]
    cases = {r["id"]: r for r in rows}
    details, blobs = [], []
    parent = PUBLIC.parent / "duan_glyph_writer"
    require(freeze["parent"] == file_hash(parent / "freeze.json"), "Pointer source parent differs")
    require(file_hash(parent / "pixels.zip") == read(parent / "freeze.json")["files"]["pixels.zip"], "Source archive differs")
    with (ZipFile(PUBLIC / "specimens.zip") as specimens, ZipFile(PUBLIC / "pixels.zip") as original,
          ZipFile(parent / "pixels.zip") as sources):
        for name, placements in (
            ("first_unfamiliar", [("lemma", "Source clause", 4, 196, .93), ("no_copy", "No copy", 256, 196, .93),
                                  ("full", "Pointer · stopped", 465, 196, .93)]),
            ("first_full_vs_no_copy", [("lemma", "Source clause", 4, 284, .93), ("no_copy", "No copy · stopped", 256, 284, .93),
                                       ("full", "Pointer · all 256 glyphs", 4, 343, .625)])):
            spec = score["specimens"][name]
            row = cases[spec["id"]]
            require(spec["source"] == row["source"] and spec["arms"] == row["arms"], "Specimen differs from emission")
            for role, label, x, y, scale in placements:
                member = f"{name}/{role}.png"
                data = specimens.read(member)
                digest = row["source"] if role == "lemma" else row["arms"][role]["png"]
                archive = sources if role == "lemma" else original
                require(sha(data) == digest and data == archive.read(digest + ".png"), "Displayed PNG differs")
                labels.append([label, x, y, 220, 18, 13, "axis"])
                place_png(details, blobs, spec["id"], role, member, data, x, y+22, scale)
        with Image.open(BytesIO(blobs[0])) as lemma, Image.open(BytesIO(blobs[2])) as reply:
            require(lemma.crop((96,0,128,32)).tobytes() == reply.crop((32,0,64,32)).tobytes(), "Copied tile differs")
    require(next(r["id"] for r in rows if r["arms"]["full"]["png"] != r["arms"]["no_copy"]["png"])
            == score["specimens"]["first_full_vs_no_copy"]["id"], "First pointer change differs")
    return dict(file=NAME, score=verify["score_sha256"], archive=verify["specimens_sha256"], freeze=score["freeze"],
                verification=file_hash(PUBLIC / "verification.json"), table=table, details=details,
                layout=dict(width=656, height=530, labels=labels,
                            table=dict(x=4, y=29, height=122, columns=[234,100,101,108,105], size=13)),
                notes="All six displayed source and answer PNGs are complete. The exchange uses a different "
                      "pictured clause from the same entry. The 256-glyph output is the original eight-row image."), blobs


def publish_plate(record, blobs, receipt, numeric_y, build):
    name = record["file"]
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=numeric_y)
    if build:
        with TemporaryDirectory(prefix="ilm-duan-source-plate-") as temp:
            stage = Path(temp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (name + ext), FIG / (name + ext))
        receipt.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(receipt), "Native figure receipt differs")
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (21, 116), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
