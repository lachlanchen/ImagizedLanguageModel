"""PNG interface for the visual editor: title, section, preceding text, sentence, following text."""

from pathlib import Path
import argparse

import joblib
from PIL import Image
import numpy as np

from ilm.visual_lm.natural_reason import CELL, picture, read_runs
from ilm.visual_lm.standalone_sentence import Page, ink_key

ORDER = ("title", "section", "before", "sentence", "after")
SEPARATOR = 127
DEFAULT_MODEL = (
    Path(__file__).resolve().parents[2] / "models/standalone_reviewed_sentence/editor.joblib"
)


def pack(regions):
    """Lay out aligned words without breaking a word across a row or region."""
    images = [picture(regions[field]) for field in ORDER]
    canvas = Image.new(
        "L",
        (
            max(im.width for im in images),
            sum(im.height for im in images) + CELL * (len(images) - 1),
        ),
        255,
    )
    y = 0
    for i, img in enumerate(images):
        if i:
            canvas.paste(SEPARATOR, (0, y, canvas.width, y + CELL))
            y += CELL
        canvas.paste(img, (0, y))
        y += img.height
    return canvas


def unpack(image):
    image = image.convert("L")
    if image.width % CELL or image.height % CELL:
        raise ValueError("Expected an aligned 32-pixel grid")
    grid = np.asarray(image).reshape(-1, CELL, image.width)
    dividers = np.flatnonzero((grid == SEPARATOR).all(axis=(1, 2))).tolist()
    if len(dividers) != len(ORDER) - 1:
        raise ValueError("Expected four solid gray region dividers")
    starts = [0] + [i + 1 for i in dividers]
    ends = dividers + [len(grid)]
    regions, palette = {}, {}
    for field, start, end in zip(ORDER, starts, ends, strict=True):
        if start >= end:
            raise ValueError("Each region requires at least one row")
        strip = image.crop((0, start * CELL, image.width, end * CELL))
        keys = []
        for line in read_runs(strip):
            for blob in line:
                key = ink_key(blob)
                palette[key] = blob
                keys.append(key)
        regions[field] = tuple(keys)
    if not regions["sentence"]:
        raise ValueError("The selected sentence contains no visible ink")
    return Page(**regions), palette


def answer_image(sequence, palette, literals):
    return picture(
        [palette[key] if key in palette else literals[key] for key in sequence]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Trusted local fitted estimator",
    )
    args = parser.parse_args()
    editor, literals = joblib.load(args.model)
    with Image.open(args.page) as image:
        page, palette = unpack(image)
    answer, _ = editor.write(page)
    answer_image(answer, palette, literals).save(args.output, format="PNG")


if __name__ == "__main__":
    main()
