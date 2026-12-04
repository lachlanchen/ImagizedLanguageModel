"""Strict known-font normalization for the four-row derivational source page."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image

from ilm import derivative_ink as codec


def digest(raw):
    return sha256(raw).hexdigest()


def grid(page):
    with Image.open(BytesIO(page)) as im:
        if im.format != "PNG" or im.mode != "L" or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Expected a single grayscale PNG")
        if (
            im.height != len(codec.FIELDS) * codec.HEIGHT
            or im.width < codec.WIDTH
            or im.width % codec.WIDTH
        ):
            raise ValueError("Expected four rows of native character cells")
        return np.asarray(im).copy()


@lru_cache(maxsize=2)
def alphabet(face):
    return {
        g.tobytes(): ch for ch, g in zip(codec.ALPHABET, codec.atlas(face), strict=True)
    }


def canonicalize(page, face):
    if face not in codec.FONTS:
        raise ValueError("Choose a supported face")
    pixels = grid(page)
    cells = pixels.reshape(len(codec.FIELDS), codec.HEIGHT, -1, codec.WIDTH).transpose(
        0, 2, 1, 3
    )
    table = alphabet(face)
    lines = []
    for field, row in zip(codec.FIELDS, cells, strict=True):
        text = []
        for index, tile in enumerate(row):
            ch = table.get(tile.tobytes())
            if ch is None:
                raise ValueError(f"Unsupported {face} tile in {field} at cell {index}")
            text.append(ch)
        lines.append("".join(text).rstrip(" "))
    same_face = grid(codec.source(*lines, face=face))
    if not np.array_equal(pixels, same_face):
        raise ValueError("Inconsistent normalized field spacing or page padding")
    return codec.source(*lines), dict(zip(codec.FIELDS, lines, strict=True))


def prepare(page, known_face=None):
    if known_face is None:
        effective = page
        fields = codec.read_source(page)
    else:
        effective, fields = canonicalize(page, known_face)
    return effective, dict(
        input_sha256=digest(page),
        effective_sha256=digest(effective),
        known_face=known_face,
        decoded_fields=fields,
    )
