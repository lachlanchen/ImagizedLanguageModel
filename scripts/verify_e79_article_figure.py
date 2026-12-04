"""Check the two editable XY charts and the corresponding printed coordinates."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import math

from lxml import etree
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
FIGURE = "Training_arithmetic_at_matched_prediction_loss"
SOURCE = ROOT / "references/evidence/e79_learner_over_like_text/qualified_early_crossings.json"


def series(setting):
    checkpoints = setting["qualified_checkpoints"]
    times = [p["trained_seconds"] for p in checkpoints]
    assert len(times) == 21 and times == sorted(set(times))
    yield "Transformer", times, [p["test_bpc"] for p in checkpoints]
    yield "Count learner", times, [setting["counting_learner"]["target_bpc"]] * len(times)
    if "frozen_memory" in setting:
        yield "31-view memory", times, [setting["frozen_memory"]["target_bpc"]] * len(times)


def check_values(a, b):
    assert all(math.isclose(x, y, rel_tol=1e-14, abs_tol=1e-14)
               for x, y in zip(a, b, strict=True))


def check_editable(deck, settings):
    with ZipFile(deck) as archive:
        chart_files = sorted(n for n in archive.namelist() if "/charts/chart" in n and n.endswith(".xml"))
        books = sorted(n for n in archive.namelist() if n.endswith(".xlsx"))
        for key, chart, book in zip(("A", "B"), chart_files, books, strict=True):
            xml = etree.fromstring(archive.read(chart))
            workbook = load_workbook(BytesIO(archive.read(book)), read_only=True, data_only=True)
            rows = list(workbook.active.values)
            workbook.close()
            curves = xml.xpath('//*[local-name()="scatterChart"]/*[local-name()="ser"]')
            for i, (curve, (name, times, losses)) in enumerate(zip(curves, series(settings[key]), strict=True)):
                assert name == curve.xpath('string(.//*[local-name()="tx"])') == rows[0][2*i+1]
                for offset, (field, values) in enumerate((("xVal", times), ("yVal", losses))):
                    cache = curve.xpath(f'.//*[local-name()="{field}"]//*[local-name()="pt"]/*[local-name()="v"]/text()')
                    check_values(map(float, cache), values)
                    check_values([row[2*i+offset] for row in rows[1:]], values)


def check_print(page, settings):
    drawings = page.get_drawings()

    def paths(color, kind):
        return [r["rect"] for r in drawings if r["type"] == kind and r["color"] and
                tuple(round(v * 255) for v in r["color"]) == color]

    grids = sorted(paths((222, 229, 228), "s"), key=lambda r: (r.x0, r.y0))
    dots = sorted(paths((0, 118, 107), "fs"), key=lambda r: r.x0)
    assert len(grids) == 10 and len(dots) == 42
    for i, key in enumerate(("A", "B")):
        top, *_, bottom = grids[i*5:i*5+5]
        scale_x, scale_y = top.width / 310, (bottom.y0 - top.y0) / 8
        original = settings[key]
        for marker, point in zip(dots[i*21:i*21+21], original["qualified_checkpoints"], strict=True):
            assert abs((marker.x0+marker.x1)/2 - top.x0 - point["trained_seconds"]*scale_x) < .09
            assert abs((marker.y0+marker.y1)/2 - top.y0 - (10-point["test_bpc"])*scale_y) < .09
        for model, color in (("counting_learner", (160, 68, 36)), ("frozen_memory", (88, 101, 117))):
            if model in original:
                line, = [r for r in paths(color, "s") if abs(r.x0-top.x0) < .09]
                assert line.height < .05
                assert abs(line.width - original["qualified_checkpoints"][-1]["trained_seconds"]*scale_x) < .09
                assert abs(line.y0 - top.y0 - (10-original[model]["target_bpc"])*scale_y) < .09


def verify(deck, plate_page, paper_page):
    settings = json.loads(SOURCE.read_bytes())
    check_editable(deck, settings)
    check_print(plate_page, settings)
    check_print(paper_page, settings)
