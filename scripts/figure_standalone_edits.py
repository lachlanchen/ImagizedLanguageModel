"""Build the contextual editing plate from the scored development releases."""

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

PUBLIC = ROOT / "references/evidence"
PRIMARY = "standalone_reviewed_sentence"
WIDER = "standalone_full_title"
NAME = "Editing_a_sentence_with_its_pictured_title"
MISS = EV / "standalone_edit_examples"
RECEIPT = EV / "standalone_edit_article_figure.json"
ROLES = ("source", "identity", "trained")


def image_hash(case, role):
    return case["source_sha256"] if role == "source" else case["output_sha256"][role]


def first_edited_miss(cases):
    return next(i for i, c in enumerate(cases) if c["output_sha256"]["trained"] !=
                c["output_sha256"]["identity"] and not c["exact"]["trained"])


def collect(folder):
    score = read(PUBLIC / PRIMARY / "score.json")
    require(file_hash(folder / "pixels.zip") == score["pixels_sha256"], "Development archive differs")
    i = first_edited_miss(score["cases"])
    with ZipFile(folder / "pixels.zip") as archive:
        for role in ROLES:
            data = archive.read(f"{i:03}/{role}.png")
            require(sha(data) == image_hash(score["cases"][i], role), "Original image differs")
            MISS.mkdir(parents=True, exist_ok=True)
            (MISS / (role + ".png")).write_bytes(data)


def material():
    primary, wider = [read(PUBLIC / fit / "score.json") for fit in (PRIMARY, WIDER)]
    comparison = read(PUBLIC / WIDER / "alignment_comparison.json")
    for fit in (PRIMARY, WIDER):
        require(file_hash(PUBLIC / fit / "score.json") == comparison["score_sha256"][fit],
                "Cross-fit comparison uses different scores")
    cases = primary["cases"]
    panel = comparison["panels"]["all"]
    require(len(cases) == panel["items"] and all(
        a["id"] == b["id"] and a["output_sha256"] == b["output_sha256"]
        for a, b in zip(cases, wider["cases"], strict=True)), "Cross-fit answers differ")
    require(sum(a["candidate_set_sha256"] != b["candidate_set_sha256"]
                for a, b in zip(cases, wider["cases"], strict=True)) == panel["changed_inventory"],
            "Number of changed candidate sets differs")
    table = [["Pages scored", "Pages", "Editor", "Copy", "Exchanged", "Reachable"]]
    changed = [c for c in cases if c["all_feasible_change"]]
    for label, group in (("Full development panel", cases), ("Every reference requires an edit", changed)):
        table.append([label, str(len(group)), *[str(sum(bool(c["exact"][a]) for c in group))
                      for a in ("trained", "identity", "exchanged")], str(sum(bool(c["reachable"]) for c in group))])

    gain = primary["specimens"]["gain"]
    gains = [i for i,c in enumerate(cases) if c["exact"]["trained"] and not c["exact"]["identity"]]
    require(gains == [gain["panel_index"]] and not any(c["exact"]["identity"] and
            not c["exact"]["trained"] for c in cases), "Paired selection differs")
    selected = [gains[0], first_edited_miss(cases)]
    require(file_hash(PUBLIC / PRIMARY / "specimens.zip") == primary["specimens_sha256"]
            == wider["specimens_sha256"] == file_hash(PUBLIC / WIDER / "specimens.zip"), "Gain archive differs")
    with ZipFile(PUBLIC / PRIMARY / "specimens.zip") as archive:
        require(all(sha(archive.read(n)) == h for n,h in gain["files_sha256"].items()), "Gain member differs")
        images = [{role: archive.read(f"gain/{role}.png") for role in ROLES},
                  {role: (MISS / (role + ".png")).read_bytes() for role in ROLES}]

    labels = [["a   Agreement with any feasible human revision", 4, 0, 646, 23, 17, "heading"]]
    details, blobs = [], []
    for j, (i, inputs) in enumerate(zip(selected, images, strict=True)):
        top = (127, 331)[j]
        heading = ("b   Sole exact gain over copying", "c   First edited reply without an exact reference match")[j]
        labels.append([heading, 4, top, 648, 24, 17, "heading"])
        for role, y, label in zip(ROLES, (top+37, top+82, top+151),
                                  ("Pictured title", "Copied sentence", "Edited sentence"), strict=True):
            data = inputs[role]
            require(sha(data) == image_hash(cases[i], role), "Selected case PNG differs")
            with Image.open(BytesIO(data)) as im:
                rect = (0, 0, im.width, 32 if role == "source" else im.height)
                if role == "source":
                    require(im.crop((0,32,im.width,64)).getextrema() == (127,127), "Incomplete title field")
                crop = compact_rows(raw_png(im.crop(rect)))
                original_size = list(im.size)
            b = raw_png(crop)
            title = role == "source"
            x = 122 if title else 4
            labels.append([label, 4, y-1 if title else y-22, 210, 19, 13, "axis"])
            scale = min(1, (648-x)/crop.width)
            details.append(dict(case=cases[i]["id"], panel_index=i, label=role, member=f"{i:03}/{role}.png",
                                original_sha256=sha(data), original_size=original_size, source_rectangle=rect,
                                display_sha256=sha(b), box_css=[x,y,crop.width*scale,crop.height*scale]))
            blobs.append(b)
    layout = dict(width=656, height=533, labels=labels,
                  table=dict(x=4, y=28, height=81, columns=[232,62,66,63,113,112], size=13))
    return dict(file=NAME, scores=comparison["score_sha256"], comparison=file_hash(PUBLIC/WIDER/"alignment_comparison.json"),
                training_bank=file_hash(PUBLIC/"verified_decontext"/"bank.jsonl"),
                alignment=file_hash(PUBLIC/"standalone_title_alignment"/"result.json"),
                gain_archive=primary["specimens_sha256"], miss_archive=primary["pixels_sha256"],
                details=details, table=table, layout=layout, notes="Wikipedia contributors via Choi et al., "
                "Decontextualization (TACL 2021), CC BY-SA 3.0. Model outputs and titles are original ink. "
                "Only blank spacing is reduced. The ceiling counts pages with a reachable feasible human reference."), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=(32,90))
    if build:
        with TemporaryDirectory(prefix="ilm-standalone-figure-") as tmp:
            stage = Path(tmp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(json.loads(json.dumps(record)) == read(RECEIPT), "Contextual editing plate receipt differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    publish(not args.verify)
