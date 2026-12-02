"""Original output images, ink-preserving enlarged readings and measured coverage."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
from pptx.util import Pt
from reportlab.lib.utils import ImageReader
from scripts.figure_book_order_prior import PAPER, Plate
from scripts.figure_shared_stage_reader import frame_chart
from scripts.natural_reason_data import ROOT, digest


def tighten(blob):
    """Remove white side bearings only. Every ink pixel keeps its original intensity."""
    with Image.open(BytesIO(blob)) as im:
        img = np.array(im.convert("L"))
    pieces = []
    for y in range(0, img.shape[0], 32):
        pending = bool(pieces)
        for x in range(0, img.shape[1], 32):
            cell = img[y : y + 32, x : x + 32]
            ink = np.flatnonzero((cell < 255).any(axis=0))
            if not len(ink):
                pending = True
                continue
            if pieces:
                pieces.append(np.full((32, 7 if pending else 2), 255, np.uint8))
            pieces.append(cell[:, ink[0] : ink[-1] + 1])
            pending = False
    compact = np.concatenate(pieces, axis=1)
    assert np.array_equal(
        np.bincount(img.ravel(), minlength=256)[:255],
        np.bincount(compact.ravel(), minlength=256)[:255],
    )
    out = BytesIO()
    Image.fromarray(compact).save(out, format="PNG")
    return out.getvalue()


def build():
    pdfarchive = PAPER / "evidence"
    result = ROOT / "references/evidence/visual_reason_passage_v1"
    stats = json.loads((result / "result.json").read_text())["arms"]
    arms = ["editorial", "minimal", "contextual", "paragraph"]
    labels = [
        "Free editorial writer",
        "Learned short passage",
        "Learned contextual passage",
        "Entire paragraph",
    ]
    series = {
        key: [stats[a][field] for a in arms]
        for key, field in [("Complete", "full"), ("Partial", "partial")]
    }
    p = Plate("Writing_and_quoting_a_reason", 275)

    def add(data, path, member, x, y, max_width, scale):
        with Image.open(BytesIO(data)) as im:
            w, h = im.size
        ratio = min(max_width / w, scale)
        p.pdf.drawImage(
            ImageReader(BytesIO(data)),
            x,
            p.height - y - h * ratio,
            w * ratio,
            h * ratio,
        )
        p.slide.shapes.add_picture(
            BytesIO(data), Pt(x), Pt(y), Pt(w * ratio), Pt(h * ratio)
        )
        p.sources.append(
            dict(archive=path.name, member=member, sha256=sha256(data).hexdigest())
        )

    free = pdfarchive / "visual_suffix_writer_v1_outputs.zip"
    quote = pdfarchive / "visual_reason_passage_v1_outputs.zip"
    compact = pdfarchive / "natural_reason_display_crops.zip"
    p.text(0, 0, "a   Two free writers finish the same answer about serrano", 12, True)
    p.text(0, 19, "Whole-word control", 8.5)
    p.text(0, 41, "Crop-trained writer", 8.5)
    p.text(0, 65, "b   A learned passage retains the reason given for vinyl", 12, True)
    p.text(0, 85, "Original reply", 8.5)
    p.text(0, 104, "Same ink, closer spacing", 8.5)
    transforms = []
    with ZipFile(compact, "w", ZIP_DEFLATED) as packed:
        for archive, member, y in [
            (free, "00/whole.png", 16),
            (free, "00/crop.png", 38),
            (quote, "09/contextual.png", 100),
        ]:
            with ZipFile(archive) as original:
                raw = original.read(member)
            if archive == quote:
                add(raw, archive, member, 125, 83, 360, 0.39)
            new = tighten(raw)
            key = sha256(new).hexdigest() + ".png"
            packed.writestr(key, new)
            add(new, compact, key, 125, y, 361, 0.86)
            transforms.append(
                dict(
                    archive=archive.name,
                    member=member,
                    raw_sha=sha256(raw).hexdigest(),
                    compact=key,
                )
            )
    p.text(0, 133, "c   Which replies give a complete explanation?", 12, True)
    p.text(
        0,
        151,
        "Passage comparison, 24 entries. Identical images were graded once per case.",
        8.4,
    )
    frame_chart(p, labels, series, top=164, scale=10.5, axis_max=27)
    p.finish()
    (result / "figure.json").write_text(
        json.dumps(
            dict(
                file=p.name,
                items=p.sources,
                packed=digest(compact),
                transforms=transforms,
                arms=arms,
                series=series,
                figure=p.name + ".pdf",
                result=digest(result / "result.json"),
                crop_result=digest(
                    ROOT / "references/evidence/visual_suffix_writer_v1/result.json"
                ),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
