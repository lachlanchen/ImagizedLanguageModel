"""Build Fig. 12 after assessment. verify_figure(root=ROOT) needs only the public release.

Run python -m scripts.figure_attested_openings [--verify]. Each displayed row
is an unaltered rectangular slice of an archived answer. Reassembly onto a
white canvas must reproduce every source pixel, including all interword gaps.
"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import argparse
import json
import shutil

import fitz
import numpy as np
from openpyxl import load_workbook
from PIL import Image

from scripts.figure_word_derivation import (
    NS,
    pixels,
    plot_values,
    read,
    require,
    resolve_member,
    sha,
)

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path("publication/ilm-nature")
EV = Path("references/evidence/attested_openings")
PREVIOUS = Path("references/evidence/grounded_ink_eval/assessment.json")
ZIP = PAPER / "evidence/attested_opening_pages.zip"
LEDGER = Path("artifacts/attested_openings/ledger.json")
FIG = PAPER / "figures"
NAME = "Writing_an_attested_explanation"
SCRIPT = Path("scripts/figure_attested_openings.py")
JS = SCRIPT.with_suffix(".mjs")
LINK = "https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/" + str(ZIP)
ARMS = ("reader", "pooled", "context")
PREV_ARMS = ("reader", "ordinary", "witnessed")
LABELS = [
    "Quotation",
    "Ordinary writer",
    "Witnessed writer",
    "Quotation",
    "Pooled edit",
    "Contextual edit",
]
METRICS = {"Grounded origin": "grounded", "Complete two-sentence answer": "complete"}
EXT = (".pptx", ".pdf", ".png")


def hash_file(path):
    return sha(path.read_bytes())


def check_hash(path, expected):
    require(hash_file(path) == expected, f"Changed file {path}")


def source_scores(root):
    inputs = read(root / EV / "inputs.json")
    old = read(root / PREVIOUS)
    emitted = read(root / EV / "emissions.json")
    result = read(root / EV / "result.json")
    for p, expected in (
        (PREVIOUS.with_name("inputs.json"), old["input_seal"]),
        (EV / "inputs.json", emitted["sources"]),
        (EV / "emissions.json", result["emissions"]),
        (ZIP, emitted["archive"]),
    ):
        check_hash(root / p, expected)
    require(emitted["archive"] == result["archive"], "Assessment archive mismatch")
    for half, digest in result["reviews"].items():
        check_hash(root / EV / f"grades_{half}.json", digest)
    roster = [r for r in inputs["cases"] if r["version"] == "natural"]
    earlier = [r for k, r in old["cases"].items() if k.endswith("/natural")]
    require(len(roster) == len(earlier) == 16, "Incorrect natural denominators")
    series = {}
    for label, metric in METRICS.items():
        values = [old["counts"][a]["natural"][metric] for a in PREV_ARMS] + [
            result["counts"][a][metric] for a in ARMS
        ]
        recount = [sum(r[a][metric] for r in earlier) for a in PREV_ARMS] + [
            sum(result["cases"][r["case"]][a][metric] for r in roster) for a in ARMS
        ]
        require(values == recount, "Chart does not reproduce individual votes")
        series[label] = values
    require(
        all(not r[a]["grammatical_both"] for r in earlier for a in PREV_ARMS),
        "Earlier grammar statement differs from assessment",
    )
    standalone = [
        sum(result["cases"][p["case"]][a]["standalone"] for p in roster) for a in ARMS
    ]
    require(
        standalone == [result["counts"][a]["standalone"] for a in ARMS],
        "Exploratory counts differ",
    )
    return roster, result, emitted, series, standalone


def regions(original):
    """Contiguous native row slices at whole-word boundaries, in reading order."""
    with Image.open(BytesIO(original)) as im:
        require(
            im.mode == "L" and im.width % 32 == im.height % 32 == 0,
            "Unexpected source raster",
        )
        a = np.array(im)
        reconstructed = Image.new("L", im.size, 255)
        pieces = []
        for top in range(0, im.height, 32):
            occupied = (a[top : top + 32].reshape(32, -1, 32) < 255).any(axis=(0, 2))
            starts = np.flatnonzero(occupied & ~np.r_[False, occupied[:-1]])
            ends = np.flatnonzero(occupied & ~np.r_[occupied[1:], False]) + 1
            chunks = []
            for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
                if chunks and e - chunks[-1][0] <= 34:
                    chunks[-1][1] = e
                else:
                    chunks.append([s, e])
            for s, e in chunks:
                box = [32 * s, top, 32 * e, top + 32]
                img = im.crop(box)
                reconstructed.paste(img, box[:2])
                stream = BytesIO()
                img.save(stream, format="PNG")
                pieces.append((box, stream.getvalue()))
        require(
            reconstructed.tobytes() == im.tobytes(),
            "Crop omitted or displaced original ink",
        )
    return pieces


def words(blob):
    """Read visual word runs. A line break alone cannot constitute a wording change."""
    from ilm.visual_lm.natural_reason import read_runs

    with Image.open(BytesIO(blob)) as im:
        return [w for line in read_runs(im) for w in line]


def specimens(root, roster, result, emitted, members):
    ordered = [r["case"] for r in roster]
    require(set(members) == set(ordered), "Incomplete natural member map")
    by_case = {r["case"]: r for r in roster}
    with ZipFile(root / ZIP) as z:
        revised = []
        for case in ordered:
            row = members[case]
            images = []
            for a in ("reader", "context"):
                m = row[a]
                blob = z.read(m["member"])
                require(
                    sha(blob) == m["sha256"] == emitted["images"][m["member"]],
                    "Wrong answer pixels",
                )
                images.append(words(blob))
            if images[0] != images[1]:
                revised.append(case)
        g = {k: result["cases"][k]["context"] for k in ordered}
        novel = [k for k in ordered if g[k]["novel_complete"]]
        primary = (novel or revised or ordered)[0]
        tag = (
            "First newly worded complete answer"
            if novel
            else ("First changed wording" if revised else "First natural answer")
        )
        failed = next((k for k in ordered if not g[k]["complete"]), None)
        picks = [(primary, tag)]
        if failed and failed != primary:
            picks.append((failed, "First incomplete answer"))
        elif failed:
            miss = next(
                (k for k in ordered if k != primary and not g[k]["grounded"]), None
            )
            if miss:
                picks.append((miss, "First missed origin"))
        details, blobs, examples = [], [], []
        for slot, (case, why) in enumerate(picks):
            row = members[case]["context"]
            raw = z.read(row["member"])
            pieces = regions(raw)
            require(pieces, "Blank selected specimen")
            examples.append(
                dict(
                    case=case,
                    head=by_case[case]["head"],
                    selection=why,
                    member=row["member"],
                    sha256=sha(raw),
                    complete=g[case]["complete"],
                    grounded=g[case]["grounded"],
                    also_first_incomplete=case == failed,
                )
            )
            for part, (box, blob) in enumerate(pieces):
                path = EV / "figure_ink" / f"{case}-{part:02d}.png"
                details.append(
                    dict(
                        case=case,
                        slot=slot,
                        archive=ZIP.name,
                        member=row["member"],
                        full_sha256=sha(raw),
                        box_xyxy=box,
                        original=str(path),
                        display_sha256=sha(blob),
                    )
                )
                blobs.append(blob)
        return examples, details, blobs


def layout(examples, details):
    # Allow the plate to devote each of the eight row slots to original ink.
    n = len(details)
    section_top, section_end = 283, 516
    line_height = min(22, (section_end - section_top - len(examples) * 34) / n)
    require(line_height >= 16, "Selected examples require a taller layout")
    y = section_top
    scale = min(
        (line_height - 1) / 32,
        623 / max(d["box_xyxy"][2] - d["box_xyxy"][0] for d in details),
    )
    for ex in examples:
        ex["heading_y"] = y
        y += 26
        for d in (d for d in details if d["case"] == ex["case"]):
            x0, y0, x1, y1 = d["box_xyxy"]
            d["box_css"] = [16, y, (x1 - x0) * scale, (y1 - y0) * scale]
            y += line_height
        y += 8


def link_source(z, parent, el, key):
    return resolve_member(z, parent, el.attrib["{" + NS["r"] + "}" + key])


def verify_exports(directory, details, blobs, series):
    deck = directory / (NAME + ".pptx")
    with ZipFile(deck) as z:
        slide_name = "ppt/slides/slide1.xml"
        slide = ET.fromstring(z.read(slide_name))
        (chart_el,) = slide.findall(".//c:chart", NS)
        part = link_source(z, slide_name, chart_el, "id")
        chart = ET.fromstring(z.read(part))
        workbook = link_source(z, part, chart.find("c:externalData", NS), "id")
        book = load_workbook(BytesIO(z.read(workbook)), data_only=True, read_only=True)
        try:
            for i, ((label, counts), s) in enumerate(
                zip(
                    series.items(),
                    chart.findall(".//c:barChart/c:ser", NS),
                    strict=True,
                )
            ):
                require(
                    s.findtext("c:tx/c:v", namespaces=NS) == label,
                    "Wrong native chart legend",
                )
                for axis, values in (("cat", LABELS), ("val", counts)):
                    require(
                        plot_values(s, axis) == list(map(str, values)),
                        "Chart cache mismatch",
                    )
                    sheet, cell_range = s.findtext(
                        f"c:{axis}/*/c:f", namespaces=NS
                    ).rsplit("!", 1)
                    ws = book[sheet.strip("'")]
                    require(
                        [
                            c.value
                            for row in ws[cell_range.replace("$", "")]
                            for c in row
                        ]
                        == values,
                        "Chart workbook mismatch",
                    )
                require(
                    ws.cell(1, 2 * i + 2).value == label, "Incorrect workbook header"
                )
        finally:
            book.close()
        pics = slide.findall(".//p:pic", NS)
        for pic, d, b in zip(pics, details, blobs, strict=True):
            image = link_source(
                z, slide_name, pic.find("p:blipFill/a:blip", NS), "embed"
            )
            require(z.read(image) == b, "PPTX substituted source pixels")
            xf = pic.find("p:spPr/a:xfrm", NS)
            box = [
                int(xf.find("a:" + tag, NS).attrib[key]) / 9525
                for tag, key in (
                    ("off", "x"),
                    ("off", "y"),
                    ("ext", "cx"),
                    ("ext", "cy"),
                )
            ]
            require(
                max(abs(x - y) for x, y in zip(box, d["box_css"], strict=True)) < 0.02,
                "Misplaced slide specimen",
            )
        require(
            LINK.encode() in z.read("ppt/slides/_rels/slide1.xml.rels"),
            "Missing archive link in slide",
        )
    with fitz.open(directory / (NAME + ".pdf")) as doc:
        page = doc[0]
        require(
            len(doc) == 1 and page.rect == fitz.Rect(0, 0, 492, 420), "Wrong PDF size"
        )
        images = page.get_image_info(xrefs=True)
        require(len(images) == len(details), "PDF specimen count")
        for d, b in zip(details, blobs, strict=True):
            x, y, w, h = d["box_css"]
            box = np.array([x, y, x + w, y + h]) * 0.75
            matches = [r for r in images if np.max(np.abs(box - r["bbox"])) < 0.17]
            require(len(matches) == 1, "PDF specimen at incorrect coordinates")
            with Image.open(
                BytesIO(doc.extract_image(matches[0]["xref"])["image"])
            ) as im:
                require(
                    (im.size, im.convert("RGB").tobytes()) == pixels(b),
                    "PDF specimen pixels differ",
                )
        require(
            any(link.get("uri") == LINK for link in page.get_links()),
            "Missing PDF archive link",
        )
        pix = page.get_pixmap(matrix=fitz.Matrix(4, 4))
        require(
            pixels((directory / (NAME + ".png")).read_bytes())
            == ((pix.width, pix.height), pix.samples),
            "PNG is not an exact export of PDF",
        )


def verify_figure(root=ROOT):
    """Verify chart cache/workbook and every public crop against archived original ink."""
    root = Path(root)
    rec = read(root / EV / "figure.json")
    roster, result, emitted, series, standalone = source_scores(root)
    for path, s in rec["bindings"].items():
        check_hash(root / path, s)
    # Public numbered archive paths follow the order of the sealed emissions.
    members = {
        r["case"]: {
            a: {
                "member": f"{i:03d}/{a}.png",
                "sha256": emitted["images"][f"{i:03d}/{a}.png"],
            }
            for a in ("reader", "context")
        }
        for i, r in enumerate(roster)
    }
    require(
        members == rec["natural_members"], "Public archive/ledger ordering mismatch"
    )
    ex, ds, bs = specimens(root, roster, result, emitted, members)
    layout(ex, ds)
    require(
        rec["file"] == NAME
        and rec["categories"] == LABELS
        and rec["series"] == series
        and rec["standalone"] == standalone
        and rec["examples"] == ex
        and rec["details"] == ds,
        "Selection or counts differ",
    )
    require(
        rec["items"]
        == [dict(original=d["original"], sha256=d["display_sha256"]) for d in ds],
        "Publication item manifest differs",
    )
    for d, b in zip(ds, bs, strict=True):
        require(
            (root / d["original"]).read_bytes() == b,
            "Public crop does not reproduce from archive",
        )
    require(set(rec["outputs"]) == set(EXT), "Missing figure product")
    for e, s in rec["outputs"].items():
        check_hash(root / FIG / (NAME + e), s)
    verify_exports(root / FIG, ds, bs, series)
    return dict(
        original_png_instances=len(bs),
        complete_archived_answers=len(ex),
        chart_series=series,
        standalone=standalone,
    )


def build(root=ROOT):
    from scripts.figure_visual_boundary_origins import render

    root = Path(root)
    roster, result, emitted, series, standalone = source_scores(root)
    check_hash(root / LEDGER, emitted["ledger"])
    ledger = {r["case"]: r["arms"] for r in read(root / LEDGER)}
    members = {
        r["case"]: {
            a: {key: ledger[r["case"]][a][key] for key in ("member", "sha256")}
            for a in ("reader", "context")
        }
        for r in roster
    }
    ex, ds, bs = specimens(root, roster, result, emitted, members)
    layout(ex, ds)
    with TemporaryDirectory(prefix="attested-opening-figure-") as tmp:
        stage = Path(tmp)
        for i, b in enumerate(bs):
            (stage / f"{i}.png").write_bytes(b)
        (stage / "examples.json").write_text(
            json.dumps(dict(examples=ex, standalone=standalone, link=LINK))
        )
        dims = render(
            stage,
            ds,
            series,
            name=NAME,
            slide=(root / JS).read_text(),
            categories=LABELS,
            title="Writing an attested explanation",
            subject="Grounded origins and complete answers on two separate Wiktionary cohorts",
        )
        verify_exports(stage, ds, bs, series)
        files = (
            SCRIPT,
            JS,
            Path("scripts/figure_visual_boundary_origins.py"),
            Path("scripts/figure_word_derivation.py"),
            EV / "inputs.json",
            EV / "emissions.json",
            EV / "result.json",
            PREVIOUS,
            ZIP,
        )
        rec = dict(
            file=NAME,
            dimensions=dims,
            categories=LABELS,
            series=series,
            standalone=standalone,
            assessment=hash_file(root / EV / "result.json"),
            ledger_sha256=emitted["ledger"],
            natural_members=members,
            examples=ex,
            details=ds,
            items=[
                dict(original=d["original"], sha256=d["display_sha256"]) for d in ds
            ],
            original_archive=str(ZIP),
            archive_sha256=emitted["archive"],
            archive_link=LINK,
            selection="First newly worded complete natural context answer, then first context wording change relative to quotation, then first natural entry. Show first incomplete answer; if it coincides, also show the first distinct grounding failure when available.",
            display="Every native ink pixel retained. Each 32-pixel row is split at word gaps after at most 34 cells, preserving long words. Blank margins removed. Direct rectangular crops use exclusive right and bottom coordinates.",
            exploratory=result["exploratory"],
            attribution=read(root / EV / "inputs.json")["release"]["attribution"],
            bindings={str(p): hash_file(root / p) for p in files},
            outputs={e: hash_file(stage / (NAME + e)) for e in EXT},
        )
        for d, b in zip(ds, bs, strict=True):
            dest = root / d["original"]
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(b)
        for e in EXT:
            shutil.copyfile(stage / (NAME + e), root / FIG / (NAME + e))
        (root / EV / "figure.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2) + "\n"
        )
    return verify_figure(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_figure() if args.verify else build(), indent=2))
