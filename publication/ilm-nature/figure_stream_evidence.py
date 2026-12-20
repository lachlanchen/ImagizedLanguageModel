"""Check numerical receipts, editable values and unchanged glyphs in the article.

Use the EquiSymbol checkout pinned in the parent tree. Each original image is
bound independently of its presentation file. RGBA and display geometry both
matter: a white glyph on a transparent canvas is not an empty, opaque sheet.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import fitz
from lxml import etree as E
from openpyxl import load_workbook
from PIL import Image


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rgba(image):
    return image.size, sha256(image.convert("RGBA").tobytes()).hexdigest()


def media(blob):
    with Image.open(BytesIO(blob)) as image:
        return rgba(image)


def sample(page, obj):
    doc = page.parent
    x = obj["xref"]
    pixels = fitz.Pixmap(doc, x)
    assert pixels.n in (1, 3) and not pixels.alpha
    image = Image.frombytes("RGB" if pixels.n == 3 else "L", (pixels.width, pixels.height), pixels.samples)
    kind, ref = doc.xref_get_key(x, "SMask")
    if kind != "null":
        assert kind == "xref"
        mask = fitz.Pixmap(doc, int(ref.split()[0]))
        assert mask.n == 1 and (mask.width, mask.height) == image.size
        image.putalpha(Image.frombytes("L", image.size, mask.samples))
    return rgba(image)


def verify_chart(data, xml, ledger):
    cache = E.fromstring(xml)
    series = cache.findall(".//{*}ser")
    sheet = list(load_workbook(BytesIO(ledger), read_only=True, data_only=True).active.values)
    assert len(sheet) == 1 + len(data["categories"])
    assert len(sheet[0]) == 2 * len(series)
    for j, (s, (name, values, _)) in enumerate(zip(series, data["series"], strict=True)):
        assert sheet[0][j*2:j*2+2] == ("Category", name)
        assert [node.text for node in s.findall(".//{*}tx//{*}v")] == [name]
        assert [node.text for node in s.findall(".//{*}cat//{*}v")] == data["categories"]
        assert [float(node.text) for node in s.findall(".//{*}val//{*}v")] == values
        for row, category, value in zip(sheet[1:], data["categories"], values, strict=True):
            assert row[j*2:j*2+2] == (category, value)


def verify_editable(spec, path, originals):
    assert digest(path) == spec["sha256"], path
    with ZipFile(path) as deck:
        root = E.fromstring(deck.read("ppt/slides/slide1.xml"))
        def field(node):
            return "".join(x.text or "" for x in node.findall(".//{*}t"))
        labels = [field(t) for t in root.findall(".//{*}sp")]
        assert labels == [x["text"] for x in spec["labels"]], (path, labels)
        tables = [[[field(t) for t in r.findall("{*}tc")] for r in tab.findall("{*}tr")]
                  for tab in root.findall(".//{*}tbl")]
        assert tables == [x["values"] for x in spec["tables"]], path
        assert len(root.findall(".//{*}pic")) == sum(originals.values()), path
        found = {media(deck.read(n)) for n in deck.namelist() if n.startswith("ppt/media/")}
        assert set(originals) == found, path
        xml = sorted(n for n in deck.namelist() if "/charts/chart" in n and n.endswith(".xml"))
        sheets = sorted(n for n in deck.namelist() if n.endswith(".xlsx"))
        for data, xc, xs in zip(spec["charts"], xml, sheets, strict=True):
            verify_chart(data, deck.read(xc), deck.read(xs))


def bars(page, data):
    """Compare heights against the declared vertical scale, independent of page scale."""
    def rgb(d):
        if not d["fill"]:
            return None
        return "#" + "".join(f"{round(255*c):02X}" for c in d["fill"])
    draw = page.get_drawings()
    colors = {s[2].upper() for s in data["series"]}
    assert len(colors) == len(data["series"])
    # Every data column, even a zero, touches the baseline. Legend
    # swatches share the fills but lie on a separate line.
    filled = [(rgb(d), d["rect"]) for d in draw if rgb(d) in colors]
    nx = len(data["categories"])
    candidates = {round(r.y1, 3) for _, r in filled}
    matches = {frozenset(i for i, (_, r) in enumerate(filled) if abs(r.y1 - y) < .1) for y in candidates}
    indices, = (s for s in matches if len(s) == len(colors) * nx)
    marks = sorted((filled[i] for i in indices), key=lambda a: a[1].x0)
    assert [c for c,r in marks] == [k.upper() for _,_,k in data["series"]] * nx
    assert all(r.width > 0 for _,r in marks)
    field = min((r["rect"] for r in draw if rgb(r) == "#FFFFFF" and
                 all((r["rect"] + (-.1, -.1, .1, .1)).contains(b) for _, b in marks)),
                key=lambda r:r.width*r.height)
    for _, values, color in data["series"]:
        columns = sorted((r for c, r in marks if color.upper() == c), key=lambda r:r.x0)
        for r, v in zip(columns, values, strict=True):
            assert abs(r.y1 - field.y1) < .12
            assert abs(r.height - field.height * v / data.get("maximum", .8)) < .12, (page.number, r, v)


def verify_pdf(spec, page, originals):
    text = "".join(page.get_text().split())
    def printed(word):
        assert "".join(word.split()) in text, (page.number, spec["figure"], word)
    for note in spec["labels"]:
        printed(note["text"])
    for table in spec["tables"]:
        for row in table["values"]:
            for value in row:
                printed(value)
    for chart in spec["charts"]:
        for name, _, _ in chart["series"]:
            printed(name)
        for category in chart["categories"]:
            printed(category)
        bars(page, chart)
    items = page.get_image_info(xrefs=True)
    pixels = Counter(sample(page, i) for i in items)
    assert pixels == originals, (page.number,spec["figure"],pixels-originals,originals-pixels)
    for i in items:
        r=fitz.Rect(i["bbox"])
        assert abs(r.width - r.height*i["width"]/i["height"]) < max(.32, .003*r.width), (page.number,r)
    return items


def verify_one(spec, figures, evidence, page=None):
    """Return one index entry and optionally confirm its placement in the article."""
    assert spec["sources"]
    for f, pin in spec["sources"].items():
        assert digest(evidence/f) == pin, f
    originals = Counter()
    for item in spec["images"]:
        src = evidence/item["file"]
        assert digest(src) == item["digest"], src
        originals[media(src.read_bytes())] += 1
    base = figures/spec["name"]
    pptx = base.with_suffix(".pptx")
    pdf = base.with_suffix(".pdf")
    png = base.with_suffix(".png")
    verify_editable(spec, pptx, originals)
    assert digest(pdf) == spec["pdf"] and digest(png) == spec["png"]
    # Measure the preview on a fresh render, before inspecting native image
    # objects. PyMuPDF caches different subsampling levels when an image
    # has already been decoded at full resolution for the source check.
    with fitz.open(pdf) as plate:
        assert len(plate) == 1
        preview = plate[0].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
        assert media(preview.tobytes("png")) == media(png.read_bytes())
    with fitz.open(pdf) as plate:
        items = verify_pdf(spec, plate[0], originals)
        for i, row in zip(items, spec["images"], strict=True):
            r = row["position"]
            target = (r["left"],r["top"],r["left"]+r["width"],r["top"]+r["height"])
            assert max(abs(v*.75-u) for v,u in zip(target,i["bbox"],strict=True)) < .18, (i["bbox"], target)
            assert sample(plate[0],i) == media((evidence/row["file"]).read_bytes())
    out = dict(file=pdf.name, pdf=spec["pdf"], editable=pptx.name, pptx=spec["sha256"],
               preview=spec["png"], original_png_instances=sum(originals.values()),
               sources=spec["sources"], editable_tables=len(spec["tables"]), charts=len(spec["charts"]))
    if page is not None:
        shown = verify_pdf(spec, page, originals)
        assert [sample(page, i) for i in shown] == [media((evidence/s["file"]).read_bytes()) for s in spec["images"]]
        out["page"] = page.number+1
    return out


def verify_front(doc, paper):
    evidence = paper.parents[1]/"RadialSpacesLearning"/"evidence"/"stream-v1"
    ledger = json.loads((paper/"evidence"/"stream_figures.json").read_text())
    records = ledger["plates"]
    discussion = ledger["discussion_after"]
    assert 0 < discussion <= len(records)
    page_text = " ".join(doc[discussion].get_text().split())
    assert "Which parts of reading benefit from keeping the image?" in page_text
    assert "Methods in brief" in page_text and "Discussion" in page_text
    assert not doc[discussion].get_images(full=True)
    assert len({r["name"] for r in records}) == len(records) > 0
    results = []
    for index, spec in enumerate(records):
        page = doc[index + (index >= discussion)]
        assert f"Fig. {index+1}" in " ".join(page.get_text().split()), (index, spec["name"])
        results.append(verify_one(spec,paper/"figures",evidence,page))
    return results
