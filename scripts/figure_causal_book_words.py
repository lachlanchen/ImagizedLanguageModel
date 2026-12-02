"""Build editable charts and embed audited generated pixels in the current article."""

from hashlib import sha256
from io import BytesIO
from math import log10
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from PIL import Image
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

from scripts.figure_book_order_prior import Plate, PAPER
from scripts.figure_passage_selector import join_words
from scripts.evaluate_book_order_prior import emit
from scripts.evaluate_causal_book_words import ARCHIVE, FRESH, load_table
from scripts.evaluate_passage_selector import read_ink, read_array
from scripts.prepare_causal_book_words import WORK, PUB, old

CLIPS = PAPER / "evidence/causal_book_examples.zip"


def strip(plate, z, name, label, y):
    blob = z.read(name + ".png")
    with Image.open(BytesIO(blob)) as image:
        w, h = image.size
    scale = min(0.42, 380 / w)
    plate.text(7, y + 1, label, 8)
    plate.pdf.drawImage(
        ImageReader(BytesIO(blob)),
        100,
        plate.height - y - scale * h,
        w * scale,
        h * scale,
    )
    plate.slide.shapes.add_picture(
        BytesIO(blob), Pt(100), Pt(y), Pt(w * scale), Pt(h * scale)
    )
    plate.sources.append(
        dict(archive=CLIPS.name, member=name + ".png", sha256=sha256(blob).hexdigest())
    )
    return y + max(15, scale * h + 2)


def chart(panel, res, rich):
    panel.text(0, 0, "a   Consecutive published words recovered", 11, True)
    arms = ["endpoint", "dense", "counts"]
    labels = ["Endpoint training", "Consecutive training", "Consecutive counts"]
    colors = ["9A674E", "216D72", "343C5D"]
    series = {}
    for a, title in zip(arms, labels, strict=True):
        vals = []
        for n in range(1, 4):
            row = res[f"prefix{n}"]
            k = rich[f"prefix{n}"]["count_correct"] if a == "counts" else row["hits"][a]
            vals.append(1000 * k / row["n"])
        series[title] = vals
    for i, title in enumerate(labels):
        panel.text(72 + i * 134, 17, title, 8, True, colors[i])
    p = panel.pdf
    xs = [105, 258, 411]
    y = lambda v: 103 - 28 * log10(v)
    panel.text(5, 34, "Per 1,000", 7)
    for v in (1, 10, 100):
        pos = y(v)
        p.setStrokeColor(HexColor("#D7DED9"))
        p.setLineWidth(0.5)
        p.line(75, panel.height - pos, 443, panel.height - pos)
        p.setFillColor(HexColor("#293E39"))
        p.setFont("Helvetica", 7)
        p.drawRightString(65, panel.height - pos - 2, str(v))
    for x, n in zip(xs, ["1 word", "2 words", "3 words"], strict=True):
        p.drawCentredString(x, panel.height - 117, n)
    for i, val in enumerate(series.values()):
        color = HexColor("#" + colors[i])
        p.setStrokeColor(color)
        p.setFillColor(color)
        p.setLineWidth(1.1)
        for j in range(2):
            p.line(
                xs[j], panel.height - y(val[j]), xs[j + 1], panel.height - y(val[j + 1])
            )
        for x, v in zip(xs, val, strict=True):
            p.circle(x, panel.height - y(v), 2.1, fill=1, stroke=0)
    data = CategoryChartData()
    data.categories = ["1 word", "2 words", "3 words"]
    for k, v in series.items():
        data.add_series(k, v)
    graph = panel.slide.shapes.add_chart(
        XL_CHART_TYPE.LINE_MARKERS, Pt(42), Pt(29), Pt(418), Pt(92), data
    ).chart
    graph.has_legend = False
    graph.value_axis.minimum_scale = 0.6
    graph.value_axis.maximum_scale = 200
    axis = graph.value_axis._element.scaling
    log = OxmlElement("c:logBase")
    log.set("val", "10")
    axis.insert(0, log)
    graph.value_axis.tick_labels.font.size = Pt(7)
    graph.category_axis.tick_labels.font.size = Pt(8)
    graph.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    for i, s in enumerate(graph.series):
        c = RGBColor.from_string(colors[i])
        s.format.line.color.rgb = c
        s.format.line.width = Pt(1.1)
        s.marker.style = XL_MARKER_STYLE.CIRCLE
        s.marker.size = 4
        s.marker.format.fill.solid()
        s.marker.format.fill.fore_color.rgb = c
        s.marker.format.line.color.rgb = c
    return series


def main():
    results = old.base.read(PUB / "scores.json")
    rich = old.base.read(PUB / "dense_counts.json")
    assert old.base.sha(ARCHIVE) == results["archive"] == rich["archive"]
    short = Plate("Consecutive_word_prediction", 184)
    long = Plate("Self_written_book_passages", 192)
    series = chart(short, results["combined"], rich["combined"])
    rows = []
    face = old.base.Ink()
    with ZipFile(ARCHIVE) as z, ZipFile(CLIPS, "w", ZIP_DEFLATED) as small:
        for split in FRESH:
            data = load_table(split)
            sources = old.base.read(WORK / (split + "-sources.json"))
            refs = [read_ink(z, split + f"/gold{j+1}") for j in range(3)]
            if split == "fiction":
                values = [read_ink(z, split + f"/dense/word{j+1}") for j in range(3)]
                i = next(
                    i
                    for i in range(len(sources))
                    if data["task"][i] == 0
                    and not data["ends"][i, :2].any()
                    and all(np.array_equal(a[i], b[i]) for a, b in zip(values, refs))
                )
                rows.append(
                    dict(
                        dataset=split, index=i, mode="dense", archive_index=i, length=3
                    )
                )
                key = split + "/dense"
                for suffix, cells in [
                    ("input", None),
                    ("gold", join_words([a[i] for a in refs])),
                    ("output", join_words([a[i] for a in values])),
                ]:
                    if suffix == "input":
                        idx = face.encode(sources[i][-32:])
                        cells = face.array()[idx]
                    emit(small, key + "/" + suffix, cells)
            indices = read_array(z, split + "/long/indices")
            i = int(indices[0])
            sequence = [read_ink(z, split + f"/long/word{j+1}")[0] for j in range(12)]
            rows.append(
                dict(dataset=split, index=i, mode="long", archive_index=0, length=12)
            )
            key = split + "/long"
            idx = face.encode(sources[i][-32:])
            for suffix, cells in [
                ("input", face.array()[idx]),
                ("gold", join_words([a[i] for a in refs])),
                ("output", join_words(sequence)),
            ]:
                emit(small, key + "/" + suffix, cells)
    with ZipFile(CLIPS) as z:
        short.text(
            0, 124, "b   First exact three-word continuation on held fiction", 10, True
        )
        y = 139
        for k, label in [
            ("input", "Final input cells"),
            ("gold", "Published"),
            ("output", "Dense model"),
        ]:
            y = strip(short, z, "fiction/dense/" + k, label, y)
        y = 0
        for j, split in enumerate(FRESH):
            long.text(
                0,
                y,
                ["a   First fiction prefix", "b   First PG-19 prefix"][j],
                10,
                True,
            )
            y += 16
            for k, label in [
                ("input", "Final input cells"),
                ("gold", "Next three in print"),
                ("output", "Model continuation"),
            ]:
                y = strip(long, z, split + "/long/" + k, label, y)
            y += 12
    short.finish()
    long.finish()
    old.base.dump(
        PUB / "figures.json",
        dict(
            archive=results["archive"],
            clips=old.base.sha(CLIPS),
            examples=rows,
            panels=[
                dict(file=short.name, items=short.sources, series=series),
                dict(file=long.name, items=long.sources),
            ],
        ),
    )


if __name__ == "__main__":
    main()
