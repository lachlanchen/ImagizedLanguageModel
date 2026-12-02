"""Compare the ink of a successful quotation with a writer exposed to causal edits."""

import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from pptx.util import Pt
from reportlab.lib.utils import ImageReader
from scripts.figure_book_order_prior import PAPER, Plate
from scripts.figure_natural_reasons import tighten
from scripts.figure_shared_stage_reader import frame_chart
from scripts.natural_reason_data import digest
from scripts.paired_visual_reasons import ARCHIVE, RESULT
from scripts.test_natural_reason_writer import store


def main():
    result = json.loads((RESULT / "result.json").read_text())
    rows = json.loads((RESULT / "outputs.json").read_text())["entries"]
    grades = json.loads((RESULT / "first_assessment.json").read_text())["grades"]
    plate = Plate("When_the_reason_changes", 274)
    plate.text(0, 0, "a   A successful quotation about serrano", 12, True)
    plate.text(0, 21, "Earlier crop-trained writer", 8.7)
    plate.text(0, 51, "b   Two explanations of henid after paired training", 12, True)
    plate.text(0, 72, "Original page", 8.7)
    plate.text(0, 99, "Edited page", 8.7)
    plate.text(
        0,
        133,
        "c   Complete answers on eight previously unused headword families",
        12,
        True,
    )
    compact = ARCHIVE.with_name("paired_reason_display_ink.zip")
    transforms = []
    with ZipFile(compact, "w", ZIP_DEFLATED) as out:
        for archive, member, y in [
            (
                ARCHIVE.with_name("visual_suffix_writer_v1_outputs.zip"),
                "00/crop.png",
                17,
            ),
            (ARCHIVE, "01/original/paired.png", 69),
            (ARCHIVE, "01/edited/paired.png", 96),
        ]:
            with ZipFile(archive) as z:
                raw = z.read(member)
            data = tighten(raw)
            h = sha256(data).hexdigest()
            dest = h + ".png"
            out.writestr(dest, data)
            w, ht = Image.open(BytesIO(data)).size
            scale = min(359 / w, 0.82)
            w, ht = w * scale, ht * scale
            plate.pdf.drawImage(
                ImageReader(BytesIO(data)), 125, plate.height - y - ht, w, ht
            )
            plate.slide.shapes.add_picture(BytesIO(data), Pt(125), Pt(y), Pt(w), Pt(ht))
            plate.sources.append(dict(archive=compact.name, member=dest, sha256=h))
            transforms.append(
                dict(
                    archive=archive.name,
                    member=member,
                    raw_sha=sha256(raw).hexdigest(),
                    compact=dest,
                )
            )
    arms = ["ordinary", "paired", "crop", "quotation"]
    series = {
        v.title(): [
            sum(
                grades[r["id"]]["complete"] and r["stopped"]
                for r in rows
                if r["arm"] == a and r["version"] == v
            )
            for a in arms
        ]
        for v in ["original", "edited"]
    }
    for i, a in enumerate(arms):
        assert (
            sum(v[i] for v in series.values())
            == result["measures"]["first"][a]["pages"]
        )
    frame_chart(
        plate,
        [
            "Ordinary editorial fit",
            "Paired editorial fit",
            "Earlier crop-trained fit",
            "Entire supplied paragraph",
        ],
        series,
        top=153,
        scale=29,
        axis_max=9,
    )
    plate.finish()
    store(
        RESULT / "figure.json",
        dict(
            file=plate.name,
            series=series,
            arms=arms,
            transforms=transforms,
            items=plate.sources,
            packed=digest(compact),
            result=digest(RESULT / "result.json"),
        ),
    )


if __name__ == "__main__":
    main()
