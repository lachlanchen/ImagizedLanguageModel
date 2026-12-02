"""Draw an edited-request example and the paired prompt scores from frozen optical predictions."""

from io import BytesIO
from hashlib import sha256
import json
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.util import Pt
from pptx.dml.color import RGBColor

from scripts.figure_book_order_prior import Plate, PAPER
from scripts.score_pictured_modifiers import OUT, WORK, pixels, sha, write_json
from scripts.evaluate_page_inventory import png
from ilm.visual_lm.dictionary_stream import strip, read_strip
from scripts.audit_history_routes import ink_reference
from scripts.train_page_inventory import KEYS
from scripts.write_lexical_clause import read_page


def main():
    result = json.loads((OUT / "result.json").read_text())
    cases = json.loads((OUT / "pages.json").read_text())
    routes = json.loads((OUT / "routes.json").read_text())
    pairs = json.loads((OUT / "qualified_questions.json").read_text())["pairs"]
    eligible = []
    keys = {pixels(k).tobytes(): n for n, k in enumerate(KEYS)}
    with ZipFile(WORK / "emissions.zip") as bank:
        for i, r in enumerate(cases):
            if r["cohort"] != "fresh" or r["version"] != "original":
                continue
            _, labels, values = read_page(BytesIO(bank.read(r["page"])))
            fields = {
                keys[k.tobytes()]: v.tobytes()
                for k, v in zip(labels, values, strict=True)
            }
            outs = [
                read_strip(BytesIO(bank.read(f))).tobytes() if f else b""
                for f in r["emitted"]
            ]
            for j, pair in enumerate(pairs):
                if pair["lang"] != "zh" or pair["kind"] != "stage":
                    continue
                ys = [ink_reference(fields, "zh", kind) for kind, _ in pair["members"]]
                if ys[0] == ys[1]:
                    continue
                correct = []
                for m in ("ordered", "fragment"):
                    ids = [routes[q][m][0] for _, q in pair["members"]]
                    correct.append(
                        all(
                            r["stopped"][k] and outs[k] == answer
                            for k, answer in zip(ids, ys, strict=True)
                        )
                    )
                priority = (
                    0 if correct == [True, False] else (1 if not correct[0] else 2)
                )
                eligible.append((priority, i, j))
    priority, i, j = min(eligible)
    r, pair = cases[i], pairs[j]
    p = Plate("Reading_which_form_was_requested", 307)
    p.text(
        0, 0, "a   Exchanging the two historical names in a printed request", 12, True
    )
    p.text(0, 18, "One source page, two questions. Entry " + r["entry"] + ".", 9)
    clip = PAPER / "evidence/pictured_modifier_outputs.zip"
    examples = []
    with ZipFile(WORK / "emissions.zip") as z, ZipFile(
        clip, "w", ZIP_DEFLATED
    ) as archive:
        installed = set()

        def place(buf, x, y, room):
            h = sha256(buf).hexdigest()
            name = h + ".png"
            if name not in installed:
                archive.writestr(name, buf)
                installed.add(name)
            w, height = Image.open(BytesIO(buf)).size
            scale = min(0.52, room / w)
            p.pdf.drawImage(
                ImageReader(BytesIO(buf)),
                x,
                p.height - y - height * scale,
                w * scale,
                height * scale,
            )
            p.slide.shapes.add_picture(
                BytesIO(buf), Pt(x), Pt(y), Pt(w * scale), Pt(height * scale)
            )
            p.sources.append(dict(archive=clip.name, member=name, sha256=h))

        for k, (kind, q) in enumerate(pair["members"]):
            y = 39 + 48 * k
            g = routes[q]["ordered"][0]
            em = r["emitted"][g]
            p.text(0, y + 1, "Question " + str(k + 1), 9, True)
            place(png(strip(pixels(q))), 67, y, 422)
            p.text(0, y + 23, "Reply", 9)
            if em:
                place(z.read(em), 67, y + 21, 422)
            examples.append(dict(question=q, requested=kind, operation=g, member=em))
    p.text(0, 143, "b   Pairs for which both operations were identified", 12, True)
    p.text(
        0,
        161,
        "Each pair is counted once before writing. The source entries do not multiply this score.",
        8.5,
    )
    for x, text, color in ((320, "English", "235970"), (391, "Chinese", "936142")):
        p.text(x, 181, text, 8, True, color)
    modes = ("fragment", "local", "pooled", "ordered")
    labels = (
        "Original fragment reader",
        "Expanded local reader",
        "Pooled field contexts",
        "Ordered field contexts",
    )
    data = CategoryChartData()
    data.categories = labels
    series = {}
    for k, (l, color) in enumerate((("en", "235970"), ("zh", "936142"))):
        vals = []
        for idx, (m, label) in enumerate(zip(modes, labels, strict=True)):
            records = [
                result["routes"][f"{m}/{l}/{t}"] for t in ("stage", "gloss", "order")
            ]
            n = sum(d["n"] for d in records)
            value = sum(d["correct"] for d in records)
            vals.append(value)
            assert n == 20
            y = 202 + idx * 25 + k * 8
            if not k:
                p.text(0, y, label, 8.8)
            w = value * 250 / 20
            p.pdf.setFillColor(HexColor("#" + color))
            p.pdf.rect(143, p.height - y - 4, w, 4, fill=1, stroke=0)
            p.pdf.setFont("Helvetica", 8)
            p.pdf.drawString(148 + w, p.height - y - 6, str(value))
        data.add_series(l, vals)
        series[l] = vals
    chart = p.slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Pt(139), Pt(193), Pt(291), Pt(106), data
    ).chart
    chart.has_legend = False
    chart.category_axis.reverse_order = True
    for axis in (chart.category_axis, chart.value_axis):
        axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 20
    chart.value_axis.has_major_gridlines = False
    chart.plots[0].has_data_labels = True
    chart.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    chart.plots[0].data_labels.font.size = Pt(7)
    for s, col in zip(chart.series, ("235970", "936142"), strict=True):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = RGBColor.from_string(col)
    p.finish()
    write_json(
        OUT / "figure.json",
        dict(
            file=p.name,
            items=p.sources,
            archive=sha(clip),
            result=sha(OUT / "result.json"),
            series=series,
            examples=examples,
            page=i,
            pair=j,
            priority=priority,
            entry=r["entry"],
            head=r["head"],
        ),
    )


if __name__ == "__main__":
    main()
