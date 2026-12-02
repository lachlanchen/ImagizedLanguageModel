"""Publish two complete original replies and an editable comparison of pictured questions."""

from hashlib import sha256
from io import BytesIO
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
from scripts.train_sourced_history import OUT, WORK
from scripts.etym.dictionary_parts import sha
from scripts.train_dictionary_parts import write_json


def main():
    r = json.loads((OUT / "result.json").read_text())
    assert sha(WORK / "outputs.zip") == r["archive"]
    plate = Plate("Writing_an_illustrated_character_history", 227)
    plate.text(0, 0, "a   One pictured question, three attested forms", 12, True)
    clips = PAPER / "evidence/sourced_history_outputs.zip"
    with ZipFile(WORK / "outputs.zip") as z, ZipFile(
        clips, "w", ZIP_DEFLATED
    ) as sample:
        for y, tag, label in [
            (
                18,
                "yan",
                "Yan (speech). Oracle J04903, bronze B02975 and small seal S01648.",
            ),
            (
                65,
                "zh-miss",
                "Yuan (deep). The entry supplies two forms. The writer uses the bronze form twice.",
            ),
        ]:
            member = r["examples"][tag]["member"]
            blob = z.read(member)
            sample.writestr(member, blob)
            plate.text(0, y, label, 9)
            with Image.open(BytesIO(blob)) as im:
                width, height = im.size
            scale = min(0.6, 486 / width)
            pos = y + 17
            plate.pdf.drawImage(
                ImageReader(BytesIO(blob)),
                1,
                plate.height - pos - height * scale,
                width * scale,
                height * scale,
            )
            plate.slide.shapes.add_picture(
                BytesIO(blob), Pt(1), Pt(pos), Pt(width * scale), Pt(height * scale)
            )
            plate.sources.append(
                dict(archive=clips.name, member=member, sha256=sha256(blob).hexdigest())
            )
    plate.text(
        0, 113, "b   Exact stopped answers under new visual instructions", 12, True
    )
    plate.text(
        0,
        133,
        "Two questions on each of 64 held-out headwords (128 answers per bar)",
        9,
    )
    labels = ["Forms and meaning", "Forms only", "Forms in reverse"]
    data = CategoryChartData()
    data.categories = labels
    series = {}
    for j, (lang, label, color) in enumerate(
        [("en", "English", "235970"), ("zh", "Chinese", "936142")]
    ):
        nums = [
            r["stats"][f"repeated/new/{lang}/{kind}/original"]["exact"]
            for kind in ("full", "list", "reverse")
        ]
        series[lang] = nums
        data.add_series(label, nums)
        plate.text(320 + j * 65, 149, label, 8, True, color)
        for i, (text, n) in enumerate(zip(labels, nums, strict=True)):
            y = 166 + 19 * i + 7 * j
            if not j:
                plate.text(0, y, text, 9)
            width = 285 * n / 128
            plate.pdf.setFillColor(HexColor("#" + color))
            plate.pdf.rect(128, plate.height - y - 5, width, 5, fill=1, stroke=0)
            plate.pdf.setFont("Helvetica", 8)
            plate.pdf.drawString(132 + width, plate.height - y - 6, str(n))
    chart = plate.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(124), Pt(159), Pt(319), Pt(68), data
    ).chart
    chart.has_legend = False
    chart.category_axis.reverse_order = True
    for axis in (chart.category_axis, chart.value_axis):
        axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 128
    chart.value_axis.has_major_gridlines = False
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(7)
    for s, color in zip(chart.series, ("235970", "936142"), strict=True):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = RGBColor.from_string(color)
    plate.finish()
    write_json(
        OUT / "figure.json",
        dict(file=plate.name, items=plate.sources, series=series, archive=sha(clips)),
    )


if __name__ == "__main__":
    main()
