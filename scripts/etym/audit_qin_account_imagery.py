"""Locate edition units, canvas metadata and privately stored source images for Qin."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import fitz
import requests
from PIL import Image

PRIOR = Path("artifacts/historical_translation_audit")
PRIVATE = Path("artifacts/qin_account_imagery")
PUBLIC = Path("references/evidence/qin_account_imagery")
CATALOGUE = Path("references/evidence/historical_translation_audit/catalogue.jsonl.gz")
PDF_SHA = "90e51386feafe263e8c8efa9ede88926bf09f62aef9f2d8e4e9dbb8e1212af09"
CAT_SHA = "4bd80b7ecd20047f6b0b742646de0981b5de820993c495966572b5cc940f278a"
NS = "{http://www.tei-c.org/ns/1.0}"
SESSION = requests.Session()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def roster():
    assert digest(CATALOGUE.read_bytes()) == CAT_SHA
    with gzip.open(CATALOGUE, "rt") as stream:
        all_rows = list(map(json.loads, stream))
    multi = [r for r in all_rows if r.get("iiif") and r["unit_markers"] >= 2 and r["english_blocks"]]
    return multi[:20] + [r for r in all_rows if r["cul"] in (13, 60, 74)]


def retrieve(url, path):
    meta = path.with_suffix(path.suffix + ".json")
    if meta.exists():
        row = json.loads(meta.read_text())
        assert row["url"] == url and digest(path.read_bytes()) == row["sha256"]
        return row
    last_error = None
    for _ in range(3):
        try:
            result = SESSION.get(url, timeout=(8, 20))
            if result.status_code >= 500:
                result.raise_for_status()
            path.write_bytes(result.content)
            row = dict(url=url, status=result.status_code, sha256=digest(result.content))
            meta.write_text(json.dumps(row))
            return row
        except requests.RequestException as exc:
            last_error = exc
    raise RuntimeError(url) from last_error


def metadata(row):
    n = row["cul"]
    manifest = (PRIOR / f"cul{n}.json").read_bytes()
    assert digest(manifest) == row["iiif"]["sha256"]
    data = json.loads(manifest)
    tei_file = PRIVATE / f"cul{n}.tei"
    tei = retrieve(data["seeAlso"], tei_file)
    assert tei["status"] == 200
    xml = ET.fromstring(tei_file.read_bytes())
    tei["surfaces"] = len(xml.findall(f".//{NS}surface"))
    tei["zones"] = len(xml.findall(f".//{NS}zone"))
    tei["external_links"] = sorted({el.get("target") for el in xml.iter(f"{NS}ref")
                                    if el.get("target", "").startswith("http")})
    canvases = []
    for index, canvas in enumerate(data["sequences"][0]["canvases"], 1):
        item = canvas["images"][0]
        service = item["resource"]["service"]["@id"]
        pic = PRIOR / f"cul{n}-canvas{index}.jpg"
        url = service + "/full/1000,/0/default.jpg"
        if pic.exists():
            photo_sha = digest(pic.read_bytes())
        else:
            pic = PRIVATE / pic.name
            photo = retrieve(url, pic)
            assert photo["status"] == 200
            photo_sha = photo["sha256"]
        with Image.open(pic) as im:
            im.load()
            size = list(im.size)
        annotations = [retrieve(ann["@id"], PRIVATE / f"cul{n}-{index}-{j}.ann")
                       for j, ann in enumerate(canvas.get("otherContent", []))]
        canvases.append(dict(canvas=canvas["@id"], label=canvas["label"], width=canvas["width"],
                             height=canvas["height"], painting_target=item["on"], photo=url,
                             photo_sha256=photo_sha, reviewed_size=size, annotations=annotations))
    return dict(manifest=row["iiif"]["url"], sha256=digest(manifest), tei=tei,
                ranges=data.get("structures", []), canvases=canvases)


def write_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def collect_metadata():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    for r in roster():
        write_json(PRIVATE / f"cul{r['cul']}.metadata.json", metadata(r))





def rect_values(rect):
    return [round(value, 4) for value in rect]


def clipped_image(page, box):
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=fitz.Rect(box), alpha=False)
    return pix.tobytes("png")


def placed_forms(page, raw_page):
    import pikepdf

    forms = {name: (xref, bounds) for xref, name, parent, bounds in page.get_xobjects() if not parent}
    matrix = fitz.Matrix(1, 1)
    stack = []
    placements = []
    for operands, operator in pikepdf.parse_content_stream(raw_page):
        op = str(operator)
        if op == "q":
            stack.append(matrix)
        elif op == "Q":
            matrix = stack.pop()
        elif op == "cm":
            matrix = fitz.Matrix(*map(float, operands)) * matrix
        elif op == "Do" and str(operands[0])[1:] in forms:
            name = str(operands[0])[1:]
            ref, bounds = forms[name]
            box = fitz.Rect(bounds) * matrix * page.transformation_matrix
            placements.append(dict(page=page.number+1, name=name, xref=ref, bbox_pt=rect_values(box),
                                   png_sha256=digest(clipped_image(page, rect_values(box)))))
    assert not stack
    return placements


def spans_on(page):
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines", []):
            yield line["spans"]


def pdf_entries():
    import pikepdf

    raw_path = PRIOR / "qin.pdf"
    assert digest(raw_path.read_bytes()) == PDF_SHA
    entries = {}
    current = None
    side = None
    ids = {r["cul"] for r in roster()}
    with fitz.open(raw_path) as doc, pikepdf.Pdf.open(raw_path) as raw:
        for i in range(208, 359):
            page = doc[i]
            lines = list(spans_on(page))
            headings = [s for spans in lines for s in spans if s["size"] > 18 and re.match(r"CUL\d+", s["text"])]
            if headings:
                current = int(re.match(r"CUL(\d+)", headings[0]["text"])[1])
                side = "unspecified"
            if current not in ids:
                continue
            row = entries.setdefault(current, dict(pages=[], forms=[], numbered=[], extra_font_spans=[]))
            row["pages"].append(i+1)
            row["forms"].extend(placed_forms(page, raw.pages[i]))
            for spans in lines:
                label = "".join(s["text"] for s in spans).strip()
                if label in {"Back:", "Front:"}:
                    side = label[:-1].lower()
                fonts = [s for s in spans if s["font"] in {"Oracular","seal"} and s["size"] > 14]
                if not fonts:
                    continue
                first = spans[0]["text"].strip()
                if not re.fullmatch(r"\d+[.]", first):
                    row["extra_font_spans"].append(dict(page=i+1, bbox_pt=rect_values(fonts[0]["bbox"])))
                    continue
                fonts = spans[1:]
                box = fitz.Rect(fonts[0]["bbox"])
                for span in fonts[1:]:
                    box |= fitz.Rect(span["bbox"])
                row["numbered"].append(dict(page=i+1, ordinal=int(first[:-1]), side=side,
                                            bbox_pt=rect_values(box), png_sha256=digest(clipped_image(page, rect_values(box))),
                                            fonts=sorted({s["font"] for s in fonts})))
    return entries

# Photo rect in 1000-width request derivative; tracing rectangle in PDF top-left points.
BOXES={
 (1,'front',1):(1,(413,1226,545,1598),210,(263,464,311,620)),
 (1,'front',2):(1,(407,930,584,1228),210,(266,343,339,457)),
 (43,'unspecified',1):(1,(324,1175,500,1643),294,(264,413,319,577)),
 (43,'unspecified',2):(1,(338,713,477,991),294,(254,253,315,348)),
 (60,'unspecified',1):(1,(352,573,580,1383),326,(265,165,329,418)),
 (74,'unspecified',1):(1,(230,950,506,1336),357,(260,268,334,369))
}

# Examination of the actual photographic derivative against the numbered reference and vector.
LANDMARKS = {
    (1,"front",1): "Lowest ruled compartment on the narrow recto: crossed hooked strokes, clear gap above the horizontal cap of the long forked terminal, ending at the chipped base.",
    (1,"front",2): "Between horizontal dividers: crossed strokes above the branching tree form; short parallel strokes and crescent with upright on the right. Red pigment and divider separate this from front 1.",
    (43,"unspecified",1): "Lower six-sign island: pinched crossed rectangle above a radiating mark and two-bar upright; the gridded lower end is opposite the darker two-sign column.",
    (43,"unspecified",2): "Middle four-sign island: upper-right crossed rectangle, angled lower-right sign; the split upper-left strokes and branching lower-left sign are separated from the other islands by bare surface.",
    (60,"unspecified",1): "Two columns below a broken tip: hooked cross upper right, fork below, long oblique strokes middle left, and boxed sign low left; the bottom-right complex sign ends above bare bone.",
    (74,"unspecified",1): "Five-sign island beside the right step of the fragment: crossed rectangle top right, angled central crescent, two-bar sign beneath first, brushlike sign left."
}


def assemble():
    PDF = pdf_entries()
    rows = []
    with fitz.open(PRIOR/"qin.pdf") as doc:
        for ix, old in enumerate(roster()):
            n = old["cul"]
            row = dict(cul=n, heji=old["literal"][0], control=ix >= 20,
                       sources=metadata(old), edition=PDF[n])
            nums = row["edition"]["numbered"]
            assert len(nums) == old["unit_markers"]
            english = {e["source_order"]:e for e in old["english_blocks"]}
            for i, unit in enumerate(nums):
                e = english.get(i)
                assert e is None or int(e["unit"]) == unit["ordinal"]
                unit["english_locator"] = e
                unit["publisher_account_region"] = None
                key = (n,unit["side"],unit["ordinal"])
                unit["sole_side"] = (n in (1, 4, 42) and unit["side"] == "back")
                unit["manual_region"] = None
                if key not in BOXES:
                    continue
                cv, b, pp, pb = BOXES[key]
                canvas = row["sources"]["canvases"][cv-1]
                name = f"cul{n}-canvas{cv}.jpg"
                photo = next(d/name for d in (PRIOR, PRIVATE) if (d/name).exists())
                with Image.open(photo) as img:
                    crop = img.crop(b).convert("RGB")
                    buf = io.BytesIO()
                    crop.save(buf,format="PNG")
                    crop_bytes = buf.getvalue()
                trace_bytes = clipped_image(doc[pp-1], pb)
                stem = f"cul{n}-{unit['side']}-{unit['ordinal']}"
                for role, raw in (("photo",crop_bytes),("trace",trace_bytes)):
                    (PRIVATE / (stem+"-"+role+".png")).write_bytes(raw)
                unit["manual_region"] = dict(photo=canvas["photo"], reviewed_size=canvas["reviewed_size"],
                                             xyxy_px=b, photo_png_sha256=digest(crop_bytes), trace_page=pp,
                                             trace_xyxy_pt=pb, trace_png_sha256=digest(trace_bytes),
                                             landmarks=LANDMARKS[key], private_stem=stem)
            rows.append(row)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    led = PUBLIC/"locations.jsonl.gz"
    data = "".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows)
    led.write_bytes(gzip.compress(data.encode(),mtime=0))
    counts = {}
    for label, pool in (("multi", rows[:20]), ("controls",rows[20:])):
        units = [u for r in pool for u in r["edition"]["numbered"]]
        ann = [a for r in pool for c in r["sources"]["canvases"] for a in c["annotations"]]
        counts[label] = dict(carriers=len(pool),pages=sum(len(r["edition"]["pages"]) for r in pool),
            vector_forms=sum(len(r["edition"]["forms"]) for r in pool),numbered_units=len(units),
            numbered_font_sets=dict(Counter("+".join(u["fonts"]) for u in units)),
            detected_english=sum(u["english_locator"] is not None for u in units),
            whole_canvas_photographs=sum(len(r["sources"]["canvases"]) for r in pool),
            tei_zones=sum(r["sources"]["tei"]["zones"] for r in pool),
            returned_annotation_status=dict(Counter(a["status"] for a in ann)),
            sole_explicit_side=sum(u["sole_side"] for u in units),
            publisher_spatial_accounts=sum(bool(u["publisher_account_region"]) for u in units),
            verified_manual_photo_and_trace_boxes=sum(bool(u["manual_region"]) for u in units))
    write_json(PUBLIC/"qualification.json",dict(protocol_sha256=digest(Path("references/qin_account_imagery_protocol.md").read_bytes()),
               pdf_sha256=PDF_SHA, catalogue_sha256=CAT_SHA,script_sha256=digest(Path(__file__).read_bytes()),
               locations_sha256=digest(led.read_bytes()),counts=counts,
               coordinates="PDF points from upper left; photograph pixel rectangles on the exact hashed derivative; xyxy ends exclusive."))
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.metadata_only:
        collect_metadata()
    else:
        assemble()
