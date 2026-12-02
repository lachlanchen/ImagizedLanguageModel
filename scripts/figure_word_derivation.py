"""Build and verify the word-derivation plate using the sealed public examples.

Publication integration: verify_figure(root=ROOT) checks the original pixel
assets, the editable chart and workbook, and the two static exports. It reads
only public files and raises ValueError on a mismatch.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import posixpath
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import fitz
from openpyxl import load_workbook
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path("publication/ilm-nature")
EVIDENCE = Path("references/evidence/optical_word_derivation")
NAME = "Writing_a_related_word_from_its_headword"
JS = Path("scripts/word_derivation_figure.mjs")
PROTOCOL = Path("references/optical_word_derivation_protocol.md")
PROTOCOL_SHA = "91c1ecaad934c502a2e59197d2eae791bb96742910ead586853059088d2df72d"
ROLES = ("question", "head", "output", "reference")
CATEGORIES = ["Unchanged head", "Frequent answer", "Nearest head", "Learned edits"]
NS = {
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return sha256(blob).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pixels(blob):
    with Image.open(BytesIO(blob)) as im:
        require(im.format == "PNG", "Expected original PNG bytes")
        return im.size, im.convert("RGB").tobytes()


def resolve_member(z, parent, rid):
    folder, base = posixpath.split(parent)
    rels = ET.fromstring(z.read(posixpath.join(folder, "_rels", base + ".rels")))
    rel = next((r for r in rels if r.get("Id") == rid), None)
    require(
        rel is not None and rel.get("TargetMode") != "External",
        "Missing internal presentation relationship",
    )
    target = rel.attrib["Target"]
    return (
        target.lstrip("/")
        if target.startswith("/")
        else posixpath.normpath(posixpath.join(folder, target))
    )


def plot_values(series, axis):
    pts = series.findall(f"c:{axis}/*/*/c:pt", NS)
    require(
        [int(p.attrib["idx"]) for p in pts] == list(range(len(pts))),
        "Reordered chart cache",
    )
    return [p.findtext("c:v", namespaces=NS) for p in pts]


def verify_payload(deck, expected_series, details, blobs):
    """Verify each role's actual image part and both representations of every plotted count."""
    slide_name = "ppt/slides/slide1.xml"
    with ZipFile(deck) as z:
        slide = ET.fromstring(z.read(slide_name))
        charts = slide.findall(".//c:chart", NS)
        require(len(charts) == 1, "Expected one editable chart on the slide")
        chart_name = resolve_member(
            z, slide_name, charts[0].attrib["{" + NS["r"] + "}id"]
        )
        chart = ET.fromstring(z.read(chart_name))
        series = chart.findall(".//c:barChart/c:ser", NS)
        require(
            len(series) == len(expected_series), "Unexpected number of chart series"
        )
        external = chart.find("c:externalData", NS)
        require(external is not None, "Missing editable chart workbook")
        book_name = resolve_member(
            z, chart_name, external.attrib["{" + NS["r"] + "}id"]
        )
        book = load_workbook(BytesIO(z.read(book_name)), read_only=True, data_only=True)
        try:
            for i, ((label, counts), s) in enumerate(
                zip(expected_series.items(), series, strict=True)
            ):
                require(
                    s.findtext("c:tx/c:v", namespaces=NS) == label
                    and plot_values(s, "cat") == CATEGORIES
                    and [int(v) for v in plot_values(s, "val")] == counts,
                    "Native chart cache differs from fit",
                )
                for axis, expected in (("cat", CATEGORIES), ("val", counts)):
                    formula = s.findtext(f"c:{axis}/*/c:f", namespaces=NS)
                    tab, address = formula.rsplit("!", 1)
                    sheet = book[tab.strip("'")]
                    actual = [
                        c.value for row in sheet[address.replace("$", "")] for c in row
                    ]
                    require(actual == expected, "Chart workbook differs from fit")
                require(
                    sheet.cell(1, 2 * i + 2).value == label,
                    "Workbook series label mismatch",
                )
        finally:
            book.close()
        pictures = slide.findall(".//p:pic", NS)
        require(len(pictures) == len(details), "Unexpected number of picture instances")
        boxes = []
        for pic, item, blob in zip(pictures, details, blobs, strict=True):
            image = pic.find("p:blipFill/a:blip", NS)
            part = resolve_member(z, slide_name, image.attrib["{" + NS["r"] + "}embed"])
            require(
                z.read(part) == blob and sha(blob) == item["display_sha256"],
                "PowerPoint image differs from original",
            )
            xf = pic.find("p:spPr/a:xfrm", NS)
            off, ext = xf.find("a:off", NS), xf.find("a:ext", NS)
            box = [
                int(el.attrib[k]) / 9525
                for el, k in ((off, "x"), (off, "y"), (ext, "cx"), (ext, "cy"))
            ]
            require(
                max(abs(x - y) for x, y in zip(box, item["box_css"], strict=True))
                < 0.02,
                "Original image is under the wrong role label or was resized",
            )
            boxes.append(box)
        return boxes


def verify_exports(figures, details, blobs, series):
    boxes = verify_payload(figures / (NAME + ".pptx"), series, details, blobs)
    with fitz.open(figures / (NAME + ".pdf")) as doc:
        require(
            len(doc) == 1 and doc[0].rect == fitz.Rect(0, 0, 492, 420),
            "Incorrect PDF page size",
        )
        instances = doc[0].get_image_info(xrefs=True)
        require(len(instances) == len(boxes), "Unexpected PDF image instance count")
        for (x, y, w, h), blob in zip(boxes, blobs, strict=True):
            bbox = [v * 0.75 for v in (x, y, x + w, y + h)]
            matches = [
                r
                for r in instances
                if max(abs(a - b) for a, b in zip(r["bbox"], bbox)) < 0.16
            ]
            require(len(matches) == 1, "PDF role position mismatch")
            embedded = doc.extract_image(matches[0]["xref"])["image"]
            with Image.open(BytesIO(embedded)) as im:
                require(
                    (im.size, im.convert("RGB").tobytes()) == pixels(blob),
                    "Static figure changed original pixels",
                )
        bitmap = doc[0].get_pixmap(matrix=fitz.Matrix(4, 4))
        require(
            pixels((figures / (NAME + ".png")).read_bytes())
            == ((bitmap.width, bitmap.height), bitmap.samples),
            "PNG differs from the displayed PDF",
        )
    return len(boxes)


def layout(details):
    """Position the complete, uncropped native strips under their role labels."""
    for d in details:
        group = 0 if d["selection"] == "success" else 1
        row = ROLES.index(d["role"])
        w, h = d["size_px"]
        # A common physical glyph scale is used unless a long strip needs to fit.
        scale = min(1, 29 / h, 244 / w)
        d["box_css"] = [
            137 + 260 * group,
            342 + 43 * row + (30 - h * scale) / 2,
            w * scale,
            h * scale,
        ]


def verify_figure(root=ROOT):
    """Check against sealed public scores and original PNGs; return counts or raise ValueError."""
    root = Path(root)
    rec = read(root / EVIDENCE / "figure.json")
    figures = root / PAPER / "figures"
    require(
        sha((root / PROTOCOL).read_bytes()) == PROTOCOL_SHA == rec["protocol_sha256"],
        "Derivation protocol mismatch",
    )
    series, details, blobs, provenance = source_material(root)
    layout(details)
    require(
        rec["series"] == series
        and rec["details"] == details
        and rec["provenance"] == provenance,
        "Chart data or public sample provenance no longer matches the research release",
    )
    require(
        rec["categories"] == CATEGORIES and rec["file"] == NAME,
        "Unexpected plate identity",
    )
    for ext in (".pptx", ".pdf", ".png"):
        require(
            sha((figures / (NAME + ext)).read_bytes()) == rec["outputs"][ext],
            "Published figure hash mismatch",
        )
    n = verify_exports(figures, details, blobs, series)
    return dict(
        original_png_instances=n,
        native_charts=1,
        workbooks=1,
        series=series,
        dimensions=rec["dimensions"],
    )


def build(root=ROOT, *, rebuild=False):
    from scripts.figure_visual_boundary_origins import render

    root = Path(root)
    require(
        sha((root / PROTOCOL).read_bytes()) == PROTOCOL_SHA, "Wrong registered protocol"
    )
    verify_selection_locally(root)
    series, details, blobs, provenance = source_material(root)
    layout(details)
    directory = root / EVIDENCE
    if not rebuild and (directory / "figure.json").exists():
        return verify_figure(root)
    with TemporaryDirectory(prefix="word-derivation-figure-") as scratch:
        stage = Path(scratch)
        for i, blob in enumerate(blobs):
            (stage / f"{i}.png").write_bytes(blob)
        dims = render(
            stage,
            details,
            series,
            name=NAME,
            slide=(root / JS).read_text(),
            categories=CATEGORIES,
            title="Writing a related word from its headword",
            subject="Optical word derivation in held word families",
        )
        verify_exports(stage, details, blobs, series)
        ext = (".pptx", ".pdf", ".png")
        record = dict(
            file=NAME,
            dimensions=dims,
            categories=CATEGORIES,
            series=series,
            details=details,
            provenance=provenance,
            protocol_sha256=PROTOCOL_SHA,
            selection="First Wiktionary case with a novel correct learned output and first Wiktionary case with an incorrect learned output in registered roster order.",
            rendering="Complete original PNGs with unchanged aspect ratio. No text rendering or crop.",
            sources={
                str(p): sha((root / p).read_bytes())
                for p in (
                    JS,
                    Path("scripts/figure_word_derivation.py"),
                    Path("scripts/figure_visual_boundary_origins.py"),
                )
            },
            outputs={e: sha((stage / (NAME + e)).read_bytes()) for e in ext},
        )
        (stage / "figure.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        for e in ext:
            shutil.copyfile(stage / (NAME + e), root / PAPER / "figures" / (NAME + e))
        shutil.copyfile(stage / "figure.json", directory / "figure.json")
    return verify_figure(root)


ARMS = ("identity", "frequency", "nearest", "program")
EXAMPLES = (("success", "novel_success"), ("failure", "failure"))
CORPUS_SHA = "4eb88f23769c3bca470027dc6bf55525d8e7bae785a80a7257b845d7134936ba"


def original_surface(blob):
    """Hash the original ink in 32×32 cell order, independently of the writer."""
    from PIL import ImageOps

    with Image.open(BytesIO(blob)) as im:
        require(
            im.mode == "L"
            and im.height == 32
            and im.width >= 32
            and im.width % 32 == 0,
            "Malformed native strip",
        )
        ink = ImageOps.invert(im)
        return sha(
            b"".join(
                ink.crop((x, 0, x + 32, 32)).tobytes() for x in range(0, im.width, 32)
            )
        )


def source_material(root):
    public = root / EVIDENCE
    result_path = public / "result.json"
    result = read(result_path)
    bindings = result["fit"]["bindings"]
    require(
        bindings["protocol"] == PROTOCOL_SHA and bindings["corpus"] == CORPUS_SHA,
        "Wrong training or corpus binding",
    )
    series = {}
    for field, label in (("pooled", "All held cases"), ("strict_novel", "Novel cases")):
        record = result[field]
        counts = [record["correct"][a] for a in ARMS]
        require(
            all(
                isinstance(v, int)
                and not isinstance(v, bool)
                and 0 <= v <= record["cases"]
                for v in counts
            ),
            "Invalid exact-match counts",
        )
        series[f"{label} (n = {record['cases']:,})"] = counts
    details, blobs = [], []
    for selection, key in EXAMPLES:
        row = result["examples"].get(key)
        if row is None:
            continue
        require(
            row["source"] == "wiktionary" and row["reply_releasable"] is True,
            f"No releasable original reply for the first public {key}",
        )
        hashes = row["png_sha256"]
        ids = row["members"]
        refs = sorted(
            (s for s in ids if s.startswith("target-")),
            key=lambda s: int(s.split("-")[1]),
        )
        require(
            refs and ids["key"] == bindings["canonical_keys"][row["relation"]],
            "Missing target or wrong question",
        )
        matching = [s for s in refs if ids[s] == ids["reply"]]
        require(
            bool(matching) == (selection == "success"),
            "Example identity disagrees with its grade",
        )
        chosen = matching[0] if matching else refs[0]
        for role, member in zip(ROLES, ("key", "head", "reply", chosen), strict=True):
            relpath = EVIDENCE / key / (member + ".png")
            blob = (root / relpath).read_bytes()
            require(
                sha(blob) == hashes[member] and original_surface(blob) == ids[member],
                f"Changed original public pixels at {relpath}",
            )
            size, _ = pixels(blob)
            details.append(
                dict(
                    selection=selection,
                    case_index=row["index"],
                    source="wiktionary",
                    relation=row["relation"],
                    role=role,
                    member=member,
                    original=str(relpath),
                    surface_sha256=ids[member],
                    display_sha256=hashes[member],
                    size_px=list(size),
                    attested_forms=len(refs),
                )
            )
            blobs.append(blob)
    provenance = dict(
        result=str(result_path.relative_to(root)),
        result_sha256=sha(result_path.read_bytes()),
        corpus_sha256=CORPUS_SHA,
        weights_sha256=result["fit"]["weights"],
        private_grade_sha256=result["private_sha256"]["grades.json"],
        private_prediction_sha256=result["private_sha256"]["predictions.json"],
        attribution=result["attribution"],
        novelty=result["novelty"],
        reference_choice="The matching attested target on success; the first attested target on error.",
    )
    return series, details, blobs, provenance


def verify_selection_locally(root):
    """Recount before building. Private case records are never copied into the plate."""
    result = read(root / EVIDENCE / "result.json")
    local = root / "artifacts/optical_word_derivation"
    for f in ("grades.json", "predictions.json", "surface_hashes.json"):
        require(
            sha((local / f).read_bytes()) == result["private_sha256"][f],
            f"Frozen {f} differs",
        )
    grades = read(local / "grades.json")
    predicted = read(local / "predictions.json")
    surfaces = read(local / "surface_hashes.json")
    public_picks = {}
    for idx, (row, pred) in enumerate(zip(grades, predicted, strict=True)):
        require(
            idx == row["index"] == pred["case"] and pred["outputs"] == row["predicted"],
            "Wrong prediction binding",
        )
        require(
            row["correct"] == {a: pred["outputs"][a] in row["targets"] for a in ARMS},
            "Grade recount differs",
        )
        if row["source"] != "wiktionary":
            continue
        if row["novel"] and row["correct"]["program"]:
            public_picks.setdefault("novel_success", row)
        elif not row["correct"]["program"]:
            public_picks.setdefault("failure", row)
    require(
        public_picks.keys() == result["examples"].keys(),
        "First public case coverage differs",
    )
    for k, g in public_picks.items():
        r = result["examples"][k]
        require(
            (r["index"], r["relation"]) == (g["index"], g["relation"]),
            "Out-of-order public example",
        )
        ids = {
            "head": g["head"],
            "key": g["key"],
            "reply": g["predicted"]["program"],
            **{f"target-{i}": v for i, v in enumerate(g["targets"])},
        }
        require(
            r["reply_releasable"]
            and ids == r["members"]
            and r["png_sha256"] == {m: surfaces[h] for m, h in ids.items()},
            "Unverified public sample",
        )
    for field, subset in (
        ("pooled", grades),
        ("strict_novel", [r for r in grades if r["novel"]]),
    ):
        require(
            result[field]
            == dict(
                cases=len(subset),
                correct={a: sum(r["correct"][a] for r in subset) for a in ARMS},
            ),
            "Summary does not reproduce frozen individual scores",
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check delivered public products without private fit files",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Render a new figure from the same sealed inputs",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            verify_figure() if args.verify else build(rebuild=args.rebuild), indent=2
        )
    )
