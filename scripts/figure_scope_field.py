"""Publish the paired historical emissions and the full natural-request comparison."""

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
from scripts.train_scope_field import OUT, WORK
from scripts.etym.dictionary_parts import sha
from scripts.train_dictionary_parts import write_json


def main():
    r = json.loads((OUT / "result.json").read_text())
    assert sha(WORK / "emissions.zip") == r["archive"]
    p = Plate("Binding_visual_instructions", 352)
    p.text(0, 0, "a   Reversing the requested inscription", 12, True)
    p.text(
        0,
        18,
        "One dictionary entry. Original answer strips. Request summaries are in English.",
        9,
    )
    rows = [
        ("historical/pass", 0, "Chinese request for the oracle form"),
        ("historical/pass", 1, "Reversed request for the bronze form"),
        ("historical/miss", 0, "English request for the oracle form"),
    ]
    archive = PAPER / "evidence/scope_field_outputs.zip"
    written = set()
    with ZipFile(WORK / "emissions.zip") as bank, ZipFile(
        archive, "w", ZIP_DEFLATED
    ) as clips:
        for i, (key, j, label) in enumerate(rows):
            example = r["examples"][key]
            name = example["reads"][j]["member"]
            blob = bank.read(name)
            if name not in written:
                clips.writestr(name, blob)
                written.add(name)
            y = 43 + 29 * i
            p.text(0, y + 3, label, 8.5)
            with Image.open(BytesIO(blob)) as im:
                w, h = im.size
            scale = min(0.72, 320 / w)
            p.pdf.drawImage(
                ImageReader(BytesIO(blob)),
                172,
                p.height - y - h * scale,
                w * scale,
                h * scale,
            )
            p.slide.shapes.add_picture(
                BytesIO(blob), Pt(172), Pt(y), Pt(w * scale), Pt(h * scale)
            )
            p.sources.append(
                dict(archive=archive.name, member=name, sha256=sha256(blob).hexdigest())
            )
    p.text(
        0,
        136,
        "b   Both opposite requests answered on the original and edited page",
        12,
        True,
    )
    p.text(0, 155, "384 trials per group (8 distinct wording pairs, 48 entries)", 9)
    p.text(311, 155, "Local", 8, True, "86644C")
    p.text(370, 155, "Persistent field", 8, True, "235970")
    labels = [
        "Origins, English questions",
        "Origins, Chinese questions",
        "Forms, English questions",
        "Forms, Chinese questions",
    ]
    data = CategoryChartData()
    data.categories = labels
    series = {}
    for j, (arm, color) in enumerate((("local", "86644C"), ("persistent", "235970"))):
        nums = [
            r["scores"][f"{arm}/natural/{lang}/{domain}"]["hit"]
            for domain in ("origin", "historical")
            for lang in ("en", "zh")
        ]
        data.add_series(arm, nums)
        series[arm] = nums
        for i, (label, n) in enumerate(zip(labels, nums)):
            y = 179 + i * 21 + 7 * j
            if not j:
                p.text(0, y, label, 8.5)
            width = 289 * n / 384
            p.pdf.setFillColor(HexColor("#" + color))
            p.pdf.rect(134, p.height - y - 4, width, 4, fill=1, stroke=0)
            p.pdf.setFont("Helvetica", 7.5)
            p.pdf.drawString(139 + width, p.height - y - 6, str(n))
    chart = p.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(126), Pt(173), Pt(330), Pt(88), data
    ).chart
    chart.has_legend = False
    chart.category_axis.reverse_order = True
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 384
    chart.value_axis.has_major_gridlines = False
    labels = chart.plots[0]
    labels.has_data_labels = True
    labels.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.data_labels.font.size = Pt(7)
    for series_obj, color in zip(chart.series, ("86644C", "235970")):
        series_obj.format.fill.solid()
        series_obj.format.fill.fore_color.rgb = RGBColor.from_string(color)
    ladder = json.loads(
        (OUT.parent / "scope_ladder_v1/frozen_writers.json").read_text()
    )
    p.text(0, 271, "c   Exchanging two field names at five distances", 12, True)
    p.text(0, 289, "Correct pairs (out of three)", 8.5)
    for i, caption in enumerate(("Closest", "2", "3", "4", "Furthest")):
        p.text(214 + 51 * i, 292, caption, 8, True)
    for j, (arm, lang) in enumerate(
        (("local", "en"), ("persistent", "en"), ("local", "zh"), ("persistent", "zh"))
    ):
        y = 304 + 11 * j
        p.text(
            0,
            y,
            ("English" if lang == "en" else "Chinese")
            + (", local windows" if arm == "local" else ", persistent field"),
            8,
        )
        for i in range(5):
            n = ladder["groups"][f"{arm}/{lang}/{i}"]["both"]
            p.text(218 + 51 * i, y, str(n), 8, bool(n))
    p.finish()
    write_json(
        OUT / "figure.json",
        dict(
            file=p.name,
            series=series,
            items=p.sources,
            archive=sha(archive),
            ladder=sha(OUT.parent / "scope_ladder_v1/frozen_writers.json"),
        ),
    )


if __name__ == "__main__":
    main()
