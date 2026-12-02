"""Replay original optical selections and render a paper plate with an editable score chart."""

import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from PIL import Image
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_TICK_LABEL_POSITION, XL_LABEL_POSITION
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
import torch
from ilm.visual_lm.dictionary_stream import strip
from scripts.etym.word_graph import PROMPTS, ROOT
from scripts.figure_book_order_prior import Plate
from scripts.lexical_request_data import PRIVATE, RESULT, WEIGHTS
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered
from scripts.write_word_graph import GraphWriter


def main():
    torch.set_num_threads(2)
    result = json.loads((RESULT / "score.json").read_text())
    fresh = json.loads((PRIVATE / "fresh-cards.json").read_text())
    cases = {r["panel"]: r for r in result["public_examples"] if r["arm"] == "paired"}
    with gzip.open(PRIVATE / "predictions.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if (
                r["source"] == "fresh"
                and r["panel"] == "scope"
                and r["arm"] == "paired"
                and not all(r["match"])
            ):
                cases["miss"] = r
                break
    writer = GraphWriter()
    images = {}
    info = {}
    for condition, r in cases.items():
        info[condition] = dict(
            word=r["word"], ask=r["ask"], relations=r["relations"], match=r["match"]
        )
        keys = [rendered(PROMPTS[k][0]) for k in r["keys"]]
        answers = [rendered(fresh[r["word"]][k]) for k in r["keys"]]
        for role, t in [
            ("head", r["word"]),
            ("key0", PROMPTS[r["keys"][0]][0]),
            ("key1", PROMPTS[r["keys"][1]][0]),
        ]:
            images[condition + "/" + role] = rendered(t)
        for j in range(2):
            images[condition + f"/value{j}"] = answers[j]
            q = rendered(r["ask"][j])
            images[condition + f"/q{j}"] = q
            _, y = writer.select(rendered(r["word"]), q, answers, keys, "paired-visual")
            assert np.array_equal(y, rendered(r["returned"][j]))
            images[condition + f"/actual{j}"] = y
            images[condition + f"/target{j}"] = rendered(r["target"][j])
    folder = WEIGHTS / "example"
    folder.mkdir(exist_ok=True)
    archive = ROOT / "publication/ilm-nature/evidence/lexical_request_replays.zip"
    blobs = {}
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for name, ink in images.items():
            buf = BytesIO()
            strip(ink).save(buf, format="PNG")
            blobs[name] = buf.getvalue()
            z.writestr(name + ".png", blobs[name])
            if name.startswith("direct/"):
                (folder / (name.split("/")[1] + ".png")).write_bytes(blobs[name])
        z.writestr("cases.json", json.dumps(info, ensure_ascii=False))
    write_json(
        folder / "card.json",
        dict(
            subject="head.png",
            rows=[dict(key=f"key{j}.png", target=f"value{j}.png") for j in range(2)],
        ),
    )
    plate = Plate("Interpreting_a_pictured_request", 272)
    p = plate.pdf
    plate.text(0, 0, "a   Both requested images correct on a pictured entry", 11, True)
    series = {}
    modes = [
        ("expanded", "Fragment memory", "678882"),
        ("direct", "Direct training", "9A7555"),
        ("paired", "Paired training", "264B68"),
    ]
    for j, (arm, label, color) in enumerate(modes):
        counts = [
            result["groups"][f"{panel}/{arm}/all"]["both"]
            for panel in ("direct", "contrast", "scope")
        ]
        series[label] = counts
        plate.text(104 + j * 123, 20, label, 8, True, color)
        for i, num in enumerate(counts):
            y = 41 + 33 * i + 8 * j
            if j == 0:
                plate.text(
                    1,
                    y + 3,
                    ["Direct requests", "Second form", "Both fields named"][i],
                    8.4,
                )
            p.setFillColor(HexColor("#" + color))
            p.rect(104, plate.height - y - 5, 300 * num / 1776, 5, fill=1, stroke=0)
            p.setFont("Helvetica", 7)
            p.drawString(109 + 300 * num / 1776, plate.height - y - 6, str(num))
    data = CategoryChartData()
    data.categories = ["Direct requests", "Second form", "Both fields named"]
    for name, vals in series.items():
        data.add_series(name, vals)
    chart = plate.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(92), Pt(34), Pt(391), Pt(100), data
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
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(7)
    plot.data_labels.show_value = True
    chart.category_axis.tick_labels.font.size = Pt(7)
    chart.value_axis.tick_labels.font.size = Pt(6)
    for s, (_, _, color) in zip(chart.series, modes):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = RGBColor.from_string(color)
    plate.text(
        0, 146, "b   Returned pixels on previously unused English entries", 11, True
    )
    for x, label in [
        (0, "Headword"),
        (144, "Requested field"),
        (266, "Attested answer"),
        (380, "Selected image"),
    ]:
        plate.text(x, 168, label, 8, True)

    def place(name, x, y, space):
        blob = blobs[name]
        with Image.open(BytesIO(blob)) as im:
            w, h = im.size
        scale = min(0.6, space / w)
        w *= scale
        h *= scale
        p.drawImage(ImageReader(BytesIO(blob)), x, plate.height - y - h, w, h)
        plate.slide.shapes.add_picture(BytesIO(blob), Pt(x), Pt(y), Pt(w), Pt(h))
        plate.sources.append(
            dict(
                archive=archive.name,
                member=name + ".png",
                sha256=sha256(blob).hexdigest(),
            )
        )

    for i, (case, j) in enumerate(
        [("direct", 0), ("direct", 1), ("miss", 0), ("miss", 1)]
    ):
        y = 183 + i * 21
        if not j:
            place(case + "/head", 0, y, 135)
        plate.text(144, y + 4, ["Ancestral form", "Source language"][j], 8.5)
        place(case + f"/target{j}", 266, y, 106)
        place(case + f"/actual{j}", 380, y, 109)
    plate.finish()
    write_json(
        RESULT / "figure.json",
        dict(
            file=plate.name,
            items=plate.sources,
            archive=sha256(archive.read_bytes()).hexdigest(),
            series=series,
        ),
    )


if __name__ == "__main__":
    main()
