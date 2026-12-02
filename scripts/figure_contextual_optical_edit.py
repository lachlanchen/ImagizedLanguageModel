"""Two local disagreements in their original ink, plus counts on the full assessed panel."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from pptx.util import Pt
from reportlab.lib.utils import ImageReader
from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.optical_rewrite import optical_words
from scripts.figure_book_order_prior import PAPER, Plate
from scripts.figure_natural_reasons import tighten
from scripts.figure_shared_stage_reader import frame_chart
from scripts.fit_grounded_optical_rewrite import as_png, raster, member
from scripts.test_contextual_optical_edit import (
    RESULT,
    WORK,
    read,
    file_hash,
    write_json,
)


def boundary(index, edits):
    return index + sum(new - old for start, old, new in edits if start + old <= index)


def build():
    stats = read(RESULT / "assessment.json")
    grades = {
        k: v
        for i in (1, 2)
        for k, v in read(RESULT / f"reading-{i}.json")["grades"].items()
    }
    ledger = {r["case"]: r["arms"] for r in read(WORK / "ledger.json")}
    blind = read(WORK / "blind.json")

    def utility(row):
        g = grades[row["id"]]
        return int(row["changed"]) * (
            int(g["faithful"] and g["grammatical"] and g["reworded"])
            - int(g["damaged"])
        )

    disagree = [
        q["case"]
        for q in blind
        if q["case"].startswith("wiki/")
        and ledger[q["case"]]["context"]["png"] != ledger[q["case"]]["always"]["png"]
    ]
    diff = {
        k: utility(ledger[k]["context"]) - utility(ledger[k]["always"])
        for k in disagree
    }
    picks = []
    for sign in (1, -1):
        key = next((k for k in disagree if sign * diff[k] > 0 and k not in picks), None)
        if key:
            picks.append(key)
    for k in disagree:
        if len(picks) >= 2:
            break
        if k not in picks:
            picks.append(k)
    assert len(picks) == 2
    plate = Plate("Reading_around_a_phrase", 271)
    archive = PAPER / "evidence/contextual_edit_reviewed_outputs.zip"
    snippets = PAPER / "evidence/contextual_edit_figure_strips.zip"
    specs = []
    with ZipFile(WORK / "emissions.zip") as z, ZipFile(
        WORK / "inputs.zip"
    ) as given, ZipFile(archive, "w") as public, ZipFile(snippets, "w") as display:
        sources = {s["case"]: s for s in read(WORK / "sources.json")}
        for q in blind:
            k = q["case"]
            raw = given.read(sources[k]["member"])
            member(public, sources[k]["member"], raw)
            for row in ledger[k].values():
                blob = z.read(row["member"])
                assert sha256(blob).hexdigest() == row["png"]
                member(public, row["member"], blob)
        for idx, k in enumerate(picks):
            arms = ledger[k]
            edits = [
                e for e in arms["always"]["edits"] if e not in arms["context"]["edits"]
            ]
            i, old, _ = edits[0]
            count = len(optical_words(raster(z.read(arms["copy"]["member"]))))
            lo, hi = max(0, i - 2), min(count, i + old + 2)
            # Include adjacent whole edit intervals when a margin cuts into one.
            for start, width, _ in arms["always"]["edits"]:
                if start < lo < start + width:
                    lo = start
                if start < hi < start + width:
                    hi = start + width
            y = idx * 64
            title = (
                "Higher-scoring contextual reply"
                if diff[k] > 0
                else (
                    "Lower-scoring contextual reply"
                    if diff[k] < 0
                    else "Equal-scoring disagreement"
                )
            )
            plate.text(0, y, f"{'ab'[idx]}   {title}", 12, True)
            for j, (arm, label) in enumerate(
                [("always", "Always apply"), ("context", "Read surrounding ink")]
            ):
                row = arms[arm]
                raw = z.read(row["member"])
                words = optical_words(raster(raw))
                a, b = boundary(lo, row["edits"]), boundary(hi, row["edits"])
                compact = tighten(as_png(picture(words[a:b])))
                short = f"{idx}-{arm}.png"
                member(display, short, compact)
                with Image.open(BytesIO(compact)) as im:
                    w, h = im.size
                factor = min(360 / w, 0.66)
                w, h = w * factor, h * factor
                yy = y + 18 + j * 21
                plate.text(0, yy + 2, label, 8.5)
                plate.pdf.drawImage(
                    ImageReader(BytesIO(compact)), 122, plate.height - yy - h, w, h
                )
                plate.slide.shapes.add_picture(
                    BytesIO(compact), Pt(122), Pt(yy), Pt(w), Pt(h)
                )
                plate.sources.append(
                    dict(
                        archive=snippets.name,
                        member=short,
                        sha256=sha256(compact).hexdigest(),
                    )
                )
                specs.append(
                    dict(
                        full=row["member"], raw=row["png"], range=[a, b], compact=short
                    )
                )
    order = ["copy", "always", "rule", "context"]
    series = {
        label: [stats["arms"][arm][field] for arm in order]
        for label, field in [("Useful", "useful"), ("Damaging", "damaging")]
    }
    plate.text(
        0, 133, "c   Outcomes on 64 held passages eligible for a visual edit", 12, True
    )
    frame_chart(
        plate,
        [
            "Keep the original",
            "Always apply",
            "Choose by phrase",
            "Choose by phrase and context",
        ],
        series,
        top=152,
        scale=5.0,
        axis_max=68,
    )
    plate.finish()
    write_json(
        RESULT / "figure.json",
        dict(
            file=plate.name,
            items=plate.sources,
            transforms=specs,
            picks=picks,
            difference=[diff[k] for k in picks],
            study=file_hash(RESULT / "assessment.json"),
            archive=file_hash(archive),
            strips=file_hash(snippets),
            series=series,
            order=order,
        ),
    )


if __name__ == "__main__":
    build()
