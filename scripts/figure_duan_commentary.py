"""Build and verify the plate of Duan's pictured notes and the returned clauses."""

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

PUBLIC = ROOT / "references/evidence/duan_commentary"
NAME = "Choosing_the_clause_explained_by_Duan"
RECEIPT = EV / "duan_commentary_article_figure.json"
ARMS = ("learned", "lexical", "first", "exchanged")
COLUMNS = [203, 102, 107, 101, 135]


def serif_panel(labels, details, blobs):
    folder = ROOT / "references/evidence/duan_cross_font"
    score = read(folder / "score.json")
    freeze = read(folder / "freeze.json")
    require(score["freeze"] == file_hash(folder / "freeze.json"), "Serif freeze differs")
    for name, digest in {**score["files"], **freeze["files"]}.items():
        require(file_hash(folder / name) == digest, f"Serif archive differs: {name}")
    with open_gzip(folder / "scores.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    counts = {a: sum(r["correct"][a] for r in rows) for a in score["correct"]}
    require(len(rows) == score["notes"] and counts == score["correct"], "Serif count differs")
    labels.extend([
        ["d   Reading the same notes in Serif", 4, 455, 645, 21, 17, "heading"],
        ["First gain", 144, 481, 160, 18, 13, "axis"], ["First loss", 348, 481, 180, 18, 13, "axis"],
        ["Raw Serif", 4, 503, 126, 18, 13, "axis"], ["Adapted Serif", 4, 533, 137, 18, 13, "axis"],
    ])
    with ZipFile(folder / "specimens.zip") as specimens, ZipFile(folder / "serif_pixels.zip") as primary:
        for won, name, x in ((True, "first_gain", 144), (False, "first_loss", 348)):
            case = next(r for r in rows if r["correct"]["adapted"] == won and r["correct"]["raw"] != won)
            spec = score["specimens"][name]
            require(case["id"] == spec["id"], "Serif specimen selection differs")
            for role, y in (("raw", 501), ("adapted", 531)):
                member = f"{name}/{role}.png"
                data = specimens.read(member)
                digest = spec["images"][role]
                require(sha(data) == digest and data == primary.read(digest + ".png"), "Original Serif output differs")
                with Image.open(BytesIO(data)) as image:
                    w, h = image.size
                details.append(dict(case=case["id"], label=role, member=member, primary_member=digest + ".png",
                                    archive="serif_pixels.zip", original_size=[w, h], display_sha256=digest,
                                    box_css=[x, y, w * 0.63, h * 0.63]))
                blobs.append(data)
    return dict(score=file_hash(folder / "score.json"), freeze=score["freeze"], counts=counts,
                archive=score["files"]["specimens.zip"], pairs=score["pairs"])


def material():
    score = read(PUBLIC / "score.json")
    for filename, field in (("specimens.zip", "specimens_sha256"), ("scores.jsonl.gz", "rows_sha256"),
                            ("preparation.json", "preparation_sha256")):
        require(file_hash(PUBLIC / filename) == score[field], f"Score binding differs for {filename}")
    with open_gzip(PUBLIC / "scores.jsonl.gz", "rt") as stream:
        rows = [r for line in stream if (r := json.loads(line))["split"] == "test"]
    table = [["Notes", "Learned", "Overlap", "First clause", "Exchanged note"]]
    for name, label, subset in (("test", "All", rows), ("test_nonliteral", "Without the clause", [r for r in rows if not r["literal"]]),
                                ("test_literal", "Containing the clause", [r for r in rows if r["literal"]])):
        counts = [sum(r["correct"][a] for r in subset) for a in ARMS]
        require(len(subset) == score[name]["notes"] and counts == [score[name]["arms"][a]["correct"] for a in ARMS],
                "Counts differ from per-note results")
        table.append([f"{label} ({len(subset):,})", *map(str, counts)])

    labels = [["a   Exact quotation of the linked clause", 4, 0, 640, 22, 17, "heading"]]
    details, blobs = [], []
    with ZipFile(PUBLIC / "specimens.zip") as specimens:
        for won, name, title, y in ((True, "first_gain", "b   First gain over glyph overlap", 151),
                                    (False, "first_loss", "c   First loss against glyph overlap", 320)):
            r = next(r for r in rows if r["correct"]["learned"] == won and r["correct"]["lexical"] != won)
            spec = score["specimens"][name]
            require(r["id"] == spec["id"] and not r["literal"], "Paired specimen or literal status differs")
            labels.append([title, 4, y, 645, 22, 17, "heading"])
            note_height = 60 if won else 20
            for role, label, x, top, scale in (
                ("note", "Duan's note", 4, y + 26, 0.625),
                ("learned", "Learned" + (" · linked clause" if won else ""), 4, y + 54 + note_height, 0.92),
                ("lexical", "Glyph overlap" + ("" if won else " · linked clause"), 331, y + 54 + note_height, 0.92),
            ):
                item = spec["images"][role]
                emitted = r["note_png"] if role == "note" else r["arms"][role]["png"]
                data = specimens.read(item["member"])
                require(sha(data) == emitted["sha256"] == item["sha256"], "Displayed bytes differ from frozen image")
                if role != "note" and r["correct"][role]:
                    require(data == specimens.read(spec["images"]["linked_clause"]["member"]), "Linked image differs")
                with Image.open(BytesIO(data)) as im:
                    w, h = im.size
                labels.append([label, x, top, 317, 18, 13, "axis"])
                details.append(dict(case=r["id"], label=role, member=item["member"], primary_member=emitted["member"],
                                    original_size=[w, h], display_sha256=sha(data),
                                    box_css=[x, top+20, w*scale, h*scale]))
                blobs.append(data)
    serif = serif_panel(labels, details, blobs)
    return dict(file=NAME, serif=serif, score=file_hash(PUBLIC / "score.json"), archive=score["specimens_sha256"],
                rows=score["rows_sha256"], freeze=score["freeze_sha256"], table=table, details=details,
                layout=dict(width=656, height=557, labels=labels,
                            table=dict(x=4, y=29, height=102, columns=COLUMNS, size=13)),
                notes="Complete original note and answer PNGs. Xu Shen, Shuowen Jiezi; Duan Yucai, "
                      "Shuowen Jiezi Zhu (1815). Transcription from shuowen.org, Apache-2.0."), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=COLUMNS, left=4, numeric_y=(27, 101))
    if build:
        with TemporaryDirectory(prefix="ilm-duan-plate-") as temp:
            stage = Path(temp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(RECEIPT), "Duan plate receipt differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
