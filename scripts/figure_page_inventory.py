"""Draw the fixed first deletion and complete-family scores from the published writers' emissions."""

from hashlib import sha256
from io import BytesIO
import gzip
import json
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from scripts.figure_book_order_prior import PAPER, Plate
from scripts.train_page_inventory import OUT, WORK, sha, write_json


def main():
    result = json.loads((OUT / "calibrated_results.json").read_text())
    assert sha(WORK / "calibrated_outputs.zip") == result["archive"]
    assert sha(WORK / "calibrated_readings.jsonl.gz") == result["receipts"]
    panel = result["entries"]["confirmation"]
    index, case = next(
        (i, row) for i, row in enumerate(panel) if len(row["stages"]) == 3
    )
    modes = ("direct", "first", "calibrated", "intended")
    labels = (
        "Original question",
        "First familiar cue",
        "Calibrated cue",
        "Intended calibrated cue",
    )
    sample = {}
    with gzip.open(WORK / "calibrated_readings.jsonl.gz", "rt") as log:
        for line in log:
            row = json.loads(line)
            if (
                row["cohort"],
                row["index"],
                row["version"],
                row["arm"],
                row["lang"],
                row["kind"],
                row["slot"],
            ) == ("confirmation", index, "missing-seal", "inventory", "en", "full", 0):
                sample[row["mode"]] = row
    assert set(sample) == set(modes)
    p = Plate("When_a_specimen_is_absent", 279)
    p.text(0, 0, "a   Answering from a page with one historical form removed", 12, True)
    p.text(
        0, 17, "“Show all specimens in order and quote the original meaning note.”", 9
    )
    p.text(0, 33, "First familiar cue", 8.7, True)
    p.text(0, 70, "Calibrated cue", 8.7, True)
    clip = PAPER / "evidence/page_inventory_outputs.zip"
    pieces = {}
    with ZipFile(WORK / "calibrated_outputs.zip") as original, ZipFile(
        clip, "w", ZIP_DEFLATED
    ) as archive:
        seen = set()

        def persist(name, data):
            if name not in seen:
                archive.writestr(name, data)
                seen.add(name)

        for mode, top in (("first", 48), ("calibrated", 85)):
            member = sample[mode]["member"]
            raw = original.read(member)
            assert member == sha256(raw).hexdigest() + ".png"
            persist(member, raw)
            pieces[member] = []
            with Image.open(BytesIO(raw)) as im:
                width, height = im.size
                for i, x in enumerate(range(0, width, 30 * 32)):
                    chunk = im.crop((x, 0, min(width, x + 30 * 32), height))
                    output = BytesIO()
                    chunk.save(output, format="PNG")
                    buf = output.getvalue()
                    digest = sha256(buf).hexdigest()
                    name = digest + ".png"
                    persist(name, buf)
                    pieces[member].append(name)
                    y = top + i * 17
                    w, h = chunk.width * 0.45, height * 0.45
                    p.pdf.drawImage(
                        ImageReader(BytesIO(buf)), 0, p.height - y - h, w, h
                    )
                    p.slide.shapes.add_picture(BytesIO(buf), Pt(0), Pt(y), Pt(w), Pt(h))
                    p.sources.append(
                        dict(archive=clip.name, member=name, sha256=digest)
                    )
    p.text(0, 131, "b   All six versions of the page answered correctly", 12, True)
    p.text(
        0,
        150,
        "Two full-history questions on each of 16 three-stage families, 32 trials per language",
        8.6,
    )
    for x, text, col in ((317, "English", "235970"), (391, "Chinese", "936142")):
        p.text(x, 167, text, 8, True, col)
    data = CategoryChartData()
    data.categories = labels
    series = {}
    for j, (lang, color) in enumerate((("en", "235970"), ("zh", "936142"))):
        vals = []
        for i, (m, label) in enumerate(zip(modes, labels, strict=True)):
            obs = result["edits"][f"confirmation/inventory/{m}/{lang}"]
            assert obs["n"] == 32
            n = obs["exact"]
            vals.append(n)
            y = 185 + i * 22 + j * 7
            if not j:
                p.text(0, y, label, 8.7)
            width = n * 270 / 32
            p.pdf.setFillColor(HexColor("#" + color))
            p.pdf.rect(134, p.height - y - 4, width, 4, fill=1, stroke=0)
            p.pdf.setFont("Helvetica", 8)
            p.pdf.drawString(138 + width, p.height - y - 6, str(n))
        data.add_series(lang, vals)
        series[lang] = vals
    ch = p.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(129), Pt(177), Pt(306), Pt(99), data
    ).chart
    ch.has_legend = False
    ch.category_axis.reverse_order = True
    for axis in (ch.category_axis, ch.value_axis):
        axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 32
    ch.value_axis.has_major_gridlines = False
    plot = ch.plots[0]
    plot.has_data_labels = True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(7)
    for s, color in zip(ch.series, ("235970", "936142"), strict=True):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = RGBColor.from_string(color)
    p.finish()
    write_json(
        OUT / "figure.json",
        dict(
            file=p.name,
            items=p.sources,
            series=series,
            archive=sha(clip),
            case=case,
            examples=sample,
            pieces=pieces,
            results=sha(OUT / "calibrated_results.json"),
        ),
    )


if __name__ == "__main__":
    main()
