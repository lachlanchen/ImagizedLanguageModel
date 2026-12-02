"""Build an editable comparison with original CPU answer pixels and a matched chart."""

from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import json
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from scripts.etym.word_graph import ROOT
from scripts.figure_book_order_prior import Plate
from scripts.lexical_clause_data import EVIDENCE, MODELS
from scripts.train_dictionary_parts import write_json


def main():
    result = json.loads((EVIDENCE / "score.json").read_text())
    plate = Plate("Writing_a_sourced_clause", 277)
    archive = ROOT / "publication/ilm-nature/evidence/lexical_clause_outputs.zip"
    chosen = [
        ("fresh-direct-1", 0, "Earlier form"),
        ("fresh-scope-0", 1, "Language requested"),
        ("historical-scope-1", 0, "Oracle form"),
        ("historical-scope-0", 1, "Bronze requested"),
    ]
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for kind, j, _ in chosen:
            member = f"{kind}/actual{j}.png"
            z.write(MODELS / "examples" / member, member)
    series = {}
    modes = [
        ("paired", "Previous reader", "85918C"),
        ("unaided", "Sentence training", "8E6545"),
        ("localized", "Span supervision", "2D586F"),
    ]
    colors = dict((name, c) for _, name, c in modes)
    plate.text(
        0,
        0,
        "a   Both written replies correct before and after a source change",
        11,
        True,
    )
    data = CategoryChartData()
    data.categories = ["Direct questions", "Two competing fields"]
    for i, (arm, name, color) in enumerate(modes):
        values = [
            result["counts"][f"{panel}/{arm}/all"]["both_pages"]
            for panel in ("direct", "scope")
        ]
        series[name] = values
        data.add_series(name, values)
        plate.text(112 + i * 124, 18, name, 8, True, color)
        for j, n in enumerate(values):
            y = 38 + 34 * j + 8 * i
            if not i:
                plate.text(1, y + 5, data.categories[j].label, 8.5)
            plate.pdf.setFillColor(HexColor("#" + color))
            plate.pdf.rect(
                112, plate.height - y - 5, 300 * n / 1776, 5, fill=1, stroke=0
            )
            plate.pdf.setFont("Helvetica", 7)
            plate.pdf.drawString(116 + 300 * n / 1776, plate.height - y - 6, str(n))
    chart = plate.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(100), Pt(31), Pt(365), Pt(71), data
    ).chart
    chart.has_legend = False
    chart.category_axis.reverse_order = True
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 2000
    chart.value_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.has_major_gridlines = False
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.data_labels.show_value = True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(7)
    for s, (_, name, _) in zip(chart.series, modes):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = RGBColor.from_string(colors[name])
    plate.text(0, 112, "b   Original answer images", 11, True)
    with ZipFile(archive) as z:
        for y, (kind, j, label) in zip((137, 169, 201, 234), chosen):
            member = f"{kind}/actual{j}.png"
            plate.strip(z, member, sha256(z.read(member)).hexdigest(), label, y)
    plate.text(
        113,
        153,
        "The recorded earlier form of infestuous is infestus.",
        8.5,
        False,
        "34434B",
    )
    plate.text(
        113,
        185,
        "The reply names the earlier form. The requested language was Japanese.",
        8.2,
        False,
        "34434B",
    )
    plate.text(
        113,
        218,
        "The final specimen matches the oracle form on the page.",
        8.2,
        False,
        "34434B",
    )
    plate.text(
        113,
        251,
        "The writer used the oracle row when the question asked for bronze.",
        8.2,
        False,
        "34434B",
    )
    plate.finish()
    write_json(
        EVIDENCE / "figure.json",
        dict(
            file=plate.name,
            items=plate.sources,
            series=series,
            archive=sha256(archive.read_bytes()).hexdigest(),
            selection=chosen,
        ),
    )


if __name__ == "__main__":
    main()
