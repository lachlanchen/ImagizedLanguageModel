"""Plot the four-page origin experiment and place its archived answer images in PDF and PowerPoint."""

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
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.figure_book_order_prior import Plate
from scripts.prepare_pictured_origin_prose import OUT, WORK
from scripts.train_dictionary_parts import write_json


def main():
    r = json.loads((OUT / "score.json").read_text())
    assert sha(WORK / "outputs.zip") == r["outputs_sha256"]
    p = Plate("Writing_from_two_source_facts", 247)
    p.text(0, 0, "a   Complete four-page families out of 240", 11, True)
    labels = ["Both values and stop", "Exact source wording"]
    data = CategoryChartData()
    data.categories = labels
    series = {}
    for j, (arm, label, color) in enumerate(
        (
            ("once", "One consultation", "907867"),
            ("repeated", "Repeated consultation", "2D586F"),
        )
    ):
        s = r["counts"][arm + "/0"]
        nums = [s["families_both"], s["families_exact"]]
        data.add_series(label, nums)
        series[label] = nums
        p.text(125 + j * 164, 19, label, 8, True, color)
        for i, n in enumerate(nums):
            y = 40 + 25 * i + 9 * j
            if j == 0:
                p.text(0, y + 2, labels[i], 8.5)
            p.pdf.setFillColor(HexColor("#" + color))
            p.pdf.rect(125, p.height - y - 5, 290 * n / 240, 5, fill=1, stroke=0)
            p.pdf.setFont("Helvetica", 7.5)
            p.pdf.drawString(130 + 290 * n / 240, p.height - y - 6, str(n))
    c = p.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(113), Pt(31), Pt(324), Pt(55), data
    ).chart
    c.has_legend = False
    c.category_axis.reverse_order = True
    c.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    c.value_axis.minimum_scale = 0
    c.value_axis.maximum_scale = 260
    c.value_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    c.value_axis.has_major_gridlines = False
    plot = c.plots[0]
    plot.has_data_labels = True
    plot.data_labels.show_value = True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(7)
    for s, color in zip(c.series, ("907867", "2D586F")):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = RGBColor.from_string(color)
    p.text(0, 102, "b   First held entry and first exact answer", 11, True)
    archive = ROOT / "publication/ilm-nature/evidence/origin_prose_output_examples.zip"
    cases = [
        (
            "000/00/once/0.png",
            "shaken",
            "One consultation. Only the language is returned.",
        ),
        (
            "000/00/repeated/0.png",
            "shaken",
            "Both facts appear. The added reading “Shinghu” is unsupported.",
        ),
        (
            r["examples"]["first-exact"]["member"],
            "infundibulo-",
            "The writer returned the complete attested sentence, “From Latin infundibulum.”",
        ),
    ]
    with ZipFile(WORK / "outputs.zip") as original, ZipFile(
        archive, "w", ZIP_DEFLATED
    ) as small:
        for i, (name, head, caption) in enumerate(cases):
            blob = original.read(name)
            small.writestr(name, blob)
            y = 124 + 39 * i
            p.text(3, y + 2, head, 9, True)
            with Image.open(BytesIO(blob)) as im:
                w, h = im.size
            scale = min(0.68, 365 / w)
            p.pdf.drawImage(
                ImageReader(BytesIO(blob)),
                108,
                p.height - y - h * scale,
                w * scale,
                h * scale,
            )
            p.slide.shapes.add_picture(
                BytesIO(blob), Pt(108), Pt(y), Pt(w * scale), Pt(h * scale)
            )
            p.text(108, y + 21, caption, 8, False, "35474A")
            p.sources.append(
                dict(archive=archive.name, member=name, sha256=sha256(blob).hexdigest())
            )
    p.finish()
    write_json(
        OUT / "figure.json",
        dict(file=p.name, series=series, archive=sha(archive), items=p.sources),
    )


if __name__ == "__main__":
    main()
