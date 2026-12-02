"""Lay out the first held passage, its reference and both frozen decoding methods."""

from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
import numpy as np
from PIL import Image
from scripts.figure_book_order_prior import Plate
from scripts.evaluate_optical_field import ARCHIVE
from scripts.audit_optical_field_output import SAMPLES
from scripts.evaluate_passage_selector import read_array
from scripts.prepare_optical_field import EVID, put, sha

CLIPS = ARCHIVE.parent / "optical_field_examples.zip"


def packed_png(rows):
    width = min(32, max(1, len(rows)))
    grid = np.zeros(((len(rows) + width - 1) // width * width, 128), np.uint8)
    grid[: len(rows)] = rows
    pixels = (
        np.unpackbits(grid, axis=1)
        .reshape(-1, width, 32, 32)
        .transpose(0, 2, 1, 3)
        .reshape(-1, width * 32)
    )
    buf = BytesIO()
    Image.fromarray(255 * (1 - pixels)).save(buf, format="PNG")
    return buf.getvalue()


def first(z, name):
    offsets = read_array(z, name + "/offsets")
    return read_array(z, name + "/pixels")[offsets[0] : offsets[1]]


def main():
    result = json.loads((EVID / "results.json").read_text())
    audited = json.loads((EVID / "decoding.json").read_text())
    assert sha(ARCHIVE.read_bytes()) == result["pixels_sha256"]
    assert sha(SAMPLES.read_bytes()) == audited["sample_sha256"]
    with ZipFile(ARCHIVE) as z, ZipFile(SAMPLES) as s:
        cells = {
            "input": read_array(z, "given/input-pixels")[0, -64:],
            "reference": read_array(z, "given/published-pixels")[0],
            "greedy": first(z, "long"),
            "sample": first(s, "6101"),
        }
    plate = Plate("Writing_from_a_glyph_field", 194)
    with ZipFile(CLIPS, "w", ZIP_DEFLATED) as z:
        for key, v in cells.items():
            z.writestr(key + ".png", packed_png(v))
    with ZipFile(CLIPS) as z:
        y = 0
        for heading, items in [
            (
                "a   A held book passage",
                (
                    ("input", "Final 64 input cells"),
                    ("reference", "Published continuation"),
                ),
            ),
            (
                "b   Two readings of the same predictive distribution",
                (("greedy", "Greedy output"), ("sample", "Sampled output")),
            ),
        ]:
            plate.text(0, y, heading, 11, True)
            y += 18
            for k, title in items:
                member = k + ".png"
                y = plate.strip(z, member, sha(z.read(member)), title, y)
            y += 6
    assert y <= plate.height + 2, (y, plate.height)
    plate.finish()
    put(
        EVID / "figure.json",
        {
            "selection": {"row": 0, "seed": 6101, "input_tail": 64},
            "source": result["pixels_sha256"],
            "samples": audited["sample_sha256"],
            "clips": sha(CLIPS.read_bytes()),
            "file": plate.name,
            "items": plate.sources,
        },
    )


if __name__ == "__main__":
    main()
