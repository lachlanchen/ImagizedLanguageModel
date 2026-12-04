"""Publish the joined WikiSplit comparison and verify each displayed source or answer."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import fitz
from lxml import etree
from PIL import Image

from scripts.figure_clause_splice import (
    ARMS,
    FOLDER,
    RECEIPT as FIT_RECEIPT,
    fit_evidence,
    png,
)
from scripts.figure_finite_subject import authenticated
from scripts.figure_optical_event_arguments import word_boxes
from scripts.figure_paired_word_binding import pixels, raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, PAPER, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

NAME = "Writing_a_second_clause_from_pictured_spans"
EV = ROOT / PAPER / "evidence"
FIG = ROOT / PAPER / "figures"
RECEIPT = EV / "clause_splice_language_figure.json"
EXAMPLES = EV / "clause_splice_examples"
NAMES = ("Copied opening", "Opening disabled", "Older ordered", "WikiSplit boundary")
AXES = ("grammar", "meaning", "complete")


def review_evidence(fit):
    language = read(FOLDER / "language.json")
    require(
        language["fit"] == fit["fit"] and language["emissions"] == fit["emissions"],
        "Language fit differs",
    )
    rows = read(FOLDER / "emissions.json")[: language["held"]]
    frozen = json.loads(
        authenticated(FOLDER / "frozen_reviews.json", language["frozen"])
    )
    votes = []
    for judge in ("review_A.json", "review_B.json"):
        scores = json.loads(authenticated(FOLDER / judge, frozen["files"][judge]))
        votes.append({r["id"]: r for r in scores})
    roster = {row["arms"][a]["id"] for row in rows for a in ARMS}
    require(
        len(roster) == language["unique_readings"]
        and all(roster <= p.keys() for p in votes),
        "Review roster differs",
    )
    totals = {a: Counter() for a in ARMS}
    paired = {a: Counter() for a in ARMS[1:]}
    first = {a: {} for a in ARMS[1:]}
    for row in rows:
        joint = {}
        for a, entry in row["arms"].items():
            g, m = (all(p[entry["id"]][axis] for p in votes) for axis in AXES[:2])
            joint[a] = g and m
            totals[a].update(grammar=int(g), meaning=int(m), complete=int(joint[a]))
        for a in paired:
            key = {
                (True, True): "both",
                (False, False): "neither",
                (True, False): "gain",
                (False, True): "loss",
            }[joint["copy"], joint[a]]
            paired[a][key] += 1
            if key in ("gain", "loss"):
                first[a].setdefault(
                    key,
                    dict(
                        case=row["id"],
                        source=row["source"],
                        candidate=row["arms"]["copy"]["image"],
                        control=row["arms"][a]["image"],
                    ),
                )
    require(
        totals == language["totals"]
        and first == language["first"]
        and all(paired[a] == language["paired"][a]["complete"] for a in paired),
        "Consensus recount differs",
    )
    g = totals["copy"]
    band_id = language["band_id"]
    gates = dict(
        more_than_no_copy=g["complete"] >= totals["no_copy"]["complete"] + 4,
        more_than_ordered=g["complete"] >= totals["ordered"]["complete"] + 4,
        fidelity=g["meaning"] >= totals["ordered"]["meaning"],
        band_active=all(v[band_id]["grammar"] and v[band_id]["meaning"] for v in votes),
    )
    require(
        gates == language["conditions"] and all(gates.values()) == language["extend"],
        "Decision differs",
    )
    return language, rows


def material():
    fit = fit_evidence()
    require(fit == read(FIT_RECEIPT), "Fit receipt differs")
    lang, rows = review_evidence(fit)
    support = read(FOLDER / "support.json")
    require(
        support["train"]["requires_copy"]
        == fit["training_opening"]
        == support["train"]["reachable"]
        and support["train"]["empty_available"] == 0
        and support["band"]["plans"] == [fit["band"]["witness"]],
        "Support census differs",
    )
    availability_path = FOLDER.parent / "clause_opening_availability/result.json"
    availability = read(availability_path)
    require(
        availability["raw_bank_verified"]
        and availability["raw_cases_verified"] == availability["comparison_pages"],
        "Opening-bank census differs",
    )
    coverage = {
        k: availability["counts"][k]
        for k in ("source_copy", "union", "both_fold_copy", "strong_upper")
    }
    history_path = FOLDER.parent / "visual_splice_specimens/result.json"
    history = read(history_path)
    require(
        history["examined"] == fit["held"] and history["selected"] == 0,
        "Historical eligibility differs",
    )
    table = [["Writer", "First", "Second", "Both", "Grammar", "Faithful", "Both"]]
    for arm, label in zip(ARMS, NAMES, strict=True):
        table.append(
            [
                label,
                *[str(fit["exact"][arm][k]) for k in ("first", "second", "joint")],
                *[str(lang["totals"][arm][k]) for k in AXES],
            ]
        )
    details, blobs, files = [], [], {}
    case_rows = {r["id"]: r for r in rows}
    with ZipFile(FOLDER / "answers.zip") as z:

        def add(key, tag, label, area, *, sentence=None, opening=None):
            original = png(z, key)
            transformed = original
            with Image.open(BytesIO(original)) as im:
                box = [0, 0, im.width, im.height]
                native_words = []
                if sentence is not None:
                    (white,) = [
                        y
                        for y in range(0, im.height, 32)
                        if im.crop((0, y, im.width, y + 32)).getextrema()[0] == 255
                    ]
                    box = (
                        [0, white + 32, im.width, im.height]
                        if sentence == 2
                        else [0, 0, im.width, white]
                    )
                    part = im.crop(box)
                    if opening is not None:
                        native_words = word_boxes(part)[:opening]
                        require(
                            native_words[0][1] == native_words[-1][1],
                            "Band opening wraps between rows",
                        )
                        part = part.crop((*native_words[0][:2], *native_words[-1][2:]))
                    transformed = raw_png(part)
            display = compact_rows(transformed)
            blob = raw_png(display)
            x, y, w, h = area
            s = min(w / display.width, h / display.height, 0.90)
            w, h = display.width * s, display.height * s
            details.append(
                dict(
                    original=key,
                    member=key + ".png",
                    case=tag,
                    label=label,
                    crop=box,
                    word_boxes_in_crop=[list(b) for b in native_words],
                    display_sha256=sha(blob),
                    box_css=[x, y + (area[3] - h) / 2, w, h],
                )
            )
            blobs.append(blob)

        band = read(FOLDER / "fit.json")["band"]
        for i, (a, k) in enumerate(zip(ARMS, (2, 1, 4, 2), strict=True)):
            key = band["arms"][a]["image"]
            add(
                key,
                "band",
                NAMES[i],
                (14 + 160 * i, 218, 150, 21),
                sentence=2,
                opening=k,
            )
        for arm, kind in (
            ("no_copy", "gain"),
            ("ordered", "loss"),
            ("boundary", "loss"),
        ):
            entry = lang["first"][arm][kind]
            row = case_rows[entry["case"]]
            directory = f"{arm}/first_{kind}"
            files[directory + "/source.png"] = row["source"]
            files[directory + "/copy.png"] = row["arms"]["copy"]["image"]
            files[directory + "/" + arm + ".png"] = row["arms"][arm]["image"]
            if arm == "boundary":
                continue
            if arm == "no_copy":
                from scripts.figure_clause_splice import clauses

                require(
                    clauses(z, entry["candidate"])[0]
                    == clauses(z, entry["control"])[0],
                    "First gain clauses differ",
                )
                add(entry["source"], directory, "Source", (127, 268, 516, 37))
                add(
                    entry["control"],
                    directory,
                    "Opening disabled",
                    (127, 308, 516, 19),
                    sentence=2,
                )
                add(
                    entry["candidate"],
                    directory,
                    "Copied opening",
                    (127, 331, 516, 19),
                    sentence=2,
                )
            else:
                add(entry["source"], directory, "Source", (127, 383, 516, 38))
                add(entry["control"], directory, "Older ordered", (127, 425, 516, 54))
                add(
                    entry["candidate"], directory, "Copied opening", (127, 483, 516, 54)
                )
        files["band/source.png"] = band["source"]
        files.update({"band/" + a + ".png": band["arms"][a]["image"] for a in ARMS})
    return dict(
        file=NAME,
        language=sha((FOLDER / "language.json").read_bytes()),
        fit=fit["fit"],
        archive=fit["archive"],
        frozen=lang["frozen"],
        support=sha((FOLDER / "support.json").read_bytes()),
        history=sha(history_path.read_bytes()),
        training_coverage=dict(
            sha256=sha(availability_path.read_bytes()),
            bank_pages=availability["bank_learning_pages"],
            comparison_pages=availability["comparison_pages"],
            **coverage,
        ),
        first=lang["first"],
        agreement=lang["agreement"],
        conditions=lang["conditions"],
        table=table,
        details=details,
        linked=files,
    ), blobs


def export(stage, record, blobs, script=Path(__file__).with_suffix(".mjs")):
    name = record["file"]
    deps = Path(
        os.environ.get(
            "ILM_PRESENTATION_DEPENDENCIES",
            Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies",
        )
    )
    skills = Path.home() / ".codex/plugins/cache/openai-primary-runtime/presentations"
    skill = Path(
        os.getenv("ILM_PRESENTATION_SKILL")
        or max(skills.glob("*/skills/presentations"), key=lambda s: s.stat().st_mtime)
    )
    (stage / "node_modules").symlink_to(
        deps / "node/node_modules", target_is_directory=True
    )
    (stage / "data.json").write_text(json.dumps(record))
    for i, b in enumerate(blobs):
        (stage / f"{i}.png").write_bytes(b)
    shutil.copyfile(script, stage / "slide.mjs")
    subprocess.run(
        [
            deps / "node/bin/node",
            stage / "slide.mjs",
            stage,
            skill,
            deps / "python/bin/python",
        ],
        cwd=stage,
        check=True,
        env={**os.environ, "RUNTIME_NODE_MODULES": str(deps / "node/node_modules")},
    )
    (stage / "output" / (name + ".pptx")).replace(stage / (name + ".pptx"))
    options = {
        k: {"type": "boolean", "value": v}
        for k, v in (
            ("UseTaggedPDF", "false"),
            ("UseLosslessCompression", "true"),
            ("ReduceImageResolution", "false"),
        )
    }
    subprocess.run(
        [
            "soffice",
            "-env:UserInstallation=" + (stage / "lo").as_uri(),
            "--headless",
            "--convert-to",
            "pdf:impress_pdf_Export:" + json.dumps(options),
            "--outdir",
            stage,
            stage / (name + ".pptx"),
        ],
        check=True,
        timeout=90,
    )
    with fitz.open(stage / (name + ".pdf")) as doc:
        doc[0].get_pixmap(matrix=fitz.Matrix(4, 4)).save(stage / (name + ".png"))


def check(
    folder,
    record,
    blobs,
    *,
    columns=(152, 70, 70, 70, 87, 87, 84),
    left=14,
    numeric_y=(32, 115),
):
    name = record["file"]
    with ZipFile(folder / (name + ".pptx")) as z:
        slide = etree.fromstring(z.read("ppt/slides/slide1.xml"))
        (table,) = slide.xpath('//*[local-name()="tbl"]')
        rows = [
            [
                "".join(cell.xpath('.//*[local-name()="t"]/text()'))
                for cell in row.xpath('./*[local-name()="tc"]')
            ]
            for row in table.xpath('./*[local-name()="tr"]')
        ]
        require(rows == record["table"], "Native table values differ")
        media = {sha(z.read(n)) for n in z.namelist() if n.startswith("ppt/media/")}
        require(all(sha(b) in media for b in blobs), "Editable evidence pixels differ")
    with fitz.open(folder / (name + ".pdf")) as doc:
        page = doc[0]
        images = page.get_image_info(xrefs=True)
        require(
            len(doc) == 1 and len(images) == len(blobs),
            "Evidence instance count differs",
        )
        for d, b in zip(record["details"], blobs, strict=True):
            x, y, w, h = d["box_css"]
            rect = [x * 0.75, y * 0.75, (x + w) * 0.75, (y + h) * 0.75]
            (info,) = [
                v
                for v in images
                if max(abs(a - c) for a, c in zip(rect, v["bbox"])) < 0.2
            ]
            extracted = doc.extract_image(info["xref"])["image"]
            if d.get("content_type") == "image/jpeg":
                with Image.open(BytesIO(extracted)) as shown, Image.open(BytesIO(b)) as original:
                    require(original.format == "JPEG" and shown.size == original.size and
                            shown.convert("RGB").tobytes() == original.convert("RGB").tobytes(),
                            "Figure PDF changed original JPEG pixels")
            else:
                require(pixels(extracted) == pixels(b), "Figure PDF changed native ink")
        # Read the printed numbers in each column in their vertical row order.
        words = page.get_text("words")
        x = left
        for col, width in enumerate(columns):
            if not all(r[col].isdigit() for r in record["table"][1:]):
                x += width
                continue
            nums = sorted(
                (w[1], w[4])
                for w in words
                if w[4].isdigit()
                and numeric_y[0] < w[1] < numeric_y[1]
                and x * 0.75 < (0.5 * (w[0] + w[2])) < (x + width) * 0.75
            )
            require(
                [v for _, v in nums] == [r[col] for r in record["table"][1:]],
                "Figure PDF table differs",
            )
            x += width
        px = page.get_pixmap(matrix=fitz.Matrix(4, 4))
        require(
            pixels((folder / (name + ".png")).read_bytes())
            == ((px.width, px.height), px.samples),
            "PNG pixels differ",
        )
    return {ext: sha((folder / (name + ext)).read_bytes()) for ext in EXTENSIONS}


def linked_files(record, publish=False):
    with ZipFile(FOLDER / "answers.zip") as z:
        for name, key in record["linked"].items():
            dst = EXAMPLES / name
            if publish:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(png(z, key))
            require(sha(dst.read_bytes()) == key, "Linked PNG differs")


def verify_figure():
    r, b = material()
    r["outputs"] = check(FIG, r, b)
    linked_files(r)
    require(r == read(RECEIPT), "Figure receipt differs")
    return r, b


def build():
    r, b = material()
    with TemporaryDirectory(prefix="ilm-clause-plate-") as td:
        stage = Path(td)
        export(stage, r, b)
        r["outputs"] = check(stage, r, b)
        for ext in EXTENSIONS:
            shutil.copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        linked_files(r, publish=True)
        RECEIPT.write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        verify_figure()
    else:
        build()
