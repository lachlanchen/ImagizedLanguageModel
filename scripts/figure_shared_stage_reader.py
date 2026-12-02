"""Draw the raw two-reply example and frame-clustered transfer scores."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.dml.color import RGBColor
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

from scripts.figure_book_order_prior import Plate, PAPER
from scripts.author_shared_stage_requests import OUT
from scripts.train_page_inventory import sha, write_json
from scripts.train_shared_stage_reader import DEST

MODES = ("fragment", "ordered", "canonical-stage", "shared-stage")
LABELS = ("Fragments", "Ordered context", "Canonical names", "Shared selection")


def frame_chart(plate, labels, series, top=164, scale=40, axis_max=6.6):
    """Draw paired counts as PDF rectangles and a native PowerPoint chart."""
    colors = ("235970", "936142")
    for k, ((lang, values), col) in enumerate(zip(series.items(), colors, strict=True)):
        plate.text(312 + 80 * k, top, lang, 8.4, True, col)
        for j, (name, num) in enumerate(zip(labels, values, strict=True)):
            y = top + 19 + j * 21 + k * 7
            if k == 0:
                plate.text(0, y, name, 8.5)
            plate.pdf.setFillColor(HexColor("#" + col))
            plate.pdf.rect(134, plate.height - y - 4, scale * num, 4, stroke=0, fill=1)
            plate.pdf.setFont("Helvetica", 7)
            plate.pdf.drawString(139 + scale * num, plate.height - y - 5, str(num))
    d = CategoryChartData()
    d.categories = labels
    for lang, values in series.items():
        d.add_series(lang, values)
    chart = plate.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(125), Pt(top + 13), Pt(310), Pt(90), d
    ).chart
    chart.has_legend = False
    chart.category_axis.reverse_order = True
    for axis in (chart.category_axis, chart.value_axis):
        axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = axis_max
    chart.value_axis.has_major_gridlines = False
    chart.plots[0].has_data_labels = True
    chart.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    chart.plots[0].data_labels.font.size = Pt(7)
    for series_obj, col in zip(chart.series, colors, strict=True):
        series_obj.format.fill.solid()
        series_obj.format.fill.fore_color.rgb = RGBColor.from_string(col)


def main():
    trial = json.loads((OUT / "result.json").read_text())
    key = next(
        key for key in ("zh-gain", "zh-miss", "zh-pass") if key in trial["examples"]
    )
    e = trial["examples"][key]
    plate = Plate("Sharing_the_reading_of_a_name", 267)
    plate.text(0, 0, "a   Changing which form is requested", 12, True)
    plate.text(
        0,
        20,
        "Same historical entry on both requests. Questions and stopped replies are original image strips.",
        8.4,
    )
    archive = PAPER / "evidence/shared_stage_outputs.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        stored = set()
        for i in (1, 2):
            y = 39 + 43 * (i - 1)
            plate.text(0, y, "Request " + str(i), 8.8, True)
            plate.text(0, y + 20, "Reply", 8.8)
            for kind, yy in (("question", y), ("answer", y + 18)):
                f = DEST / "examples" / key / (kind + str(i) + ".png")
                data = f.read_bytes()
                h = sha256(data).hexdigest()
                member = h + ".png"
                if kind == "answer":
                    assert member == e["answers"][i - 1] and e["stopped"][i - 1]
                if member not in stored:
                    z.writestr(member, data)
                    stored.add(member)
                with Image.open(BytesIO(data)) as im:
                    w, hgt = im.size
                scale = min(0.49, 423 / w)
                plate.pdf.drawImage(
                    ImageReader(BytesIO(data)),
                    64,
                    plate.height - yy - scale * hgt,
                    w * scale,
                    hgt * scale,
                )
                plate.slide.shapes.add_picture(
                    BytesIO(data), Pt(64), Pt(yy), Pt(w * scale), Pt(hgt * scale)
                )
                plate.sources.append(
                    dict(archive=archive.name, member=member, sha256=h)
                )
    plate.text(
        0,
        128,
        "b   Does the decision follow the name across all three exchanges?",
        12,
        True,
    )
    plate.text(
        0,
        148,
        "A frame earns one point if all six requests drawn from it select the intended stage.",
        8.4,
    )
    series = {}
    for lang, label in (("en", "English"), ("zh", "Chinese")):
        values = []
        for mode in MODES:
            rows = [
                cnt
                for key, cnt in trial["frames"].items()
                if key.startswith(f"{mode}/{lang}/")
            ]
            assert len(rows) == 6 and all(row["n"] == 3 for row in rows)
            values.append(sum(row["correct"] == 3 for row in rows))
        series[label] = values
    frame_chart(plate, LABELS, series)
    plate.finish()
    write_json(
        OUT / "figure.json",
        dict(
            file=plate.name,
            items=plate.sources,
            archive=sha(archive),
            result=sha(OUT / "result.json"),
            example=key,
            entry=e["entry"],
            series=series,
            selection="First original Chinese page and pair correct exclusively over canonical if available; otherwise first miss, then first success.",
        ),
    )


if __name__ == "__main__":
    main()
