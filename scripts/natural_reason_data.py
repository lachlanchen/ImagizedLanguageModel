"""Raster preparation for natural English explanations. Inference needs only PNG files."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from ilm.visual_lm.natural_reason import CELL, picture, read_runs, row_picture
from scripts.etym.dictionary_parts import FONTS, ROOT
from scripts.etym.dictionary_stream import tile

DATA = ROOT / "data/etym/private/natural_origin_reasons/joined.jsonl"
LABELS = ROOT / "datasets/ilm_etym/origin_reasons/grounded_training.jsonl"
MODELS = ROOT / "models/natural_reason_writer"
RESULT = ROOT / "references/evidence/natural_reason_writer_v1"
WORK = ROOT / "artifacts/natural_reason_writer_v1"
QUESTION = "What explanation does this dictionary entry give for the name or sense?"
SEED = 261204


def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=64)
def cmap(path, index):
    with TTFont(path, fontNumber=index, lazy=True) as font:
        return set(font.getBestCmap())


@lru_cache(maxsize=4096)
def glyph(char):
    if ord(char) in cmap(str(FONTS[0]), 0):
        pixels = tile(char)
    else:
        match = subprocess.check_output(
            [
                "fc-match",
                "-f",
                "%{file}\n%{index}",
                f":outline=true:scalable=true:charset={ord(char):04x}",
            ],
            text=True,
        ).splitlines()
        path, index = match[0], int(match[1])
        if ord(char) not in cmap(path, index):
            raise ValueError(f"No installed font contains U+{ord(char):04X}")
        font = ImageFont.truetype(path, 24, index=index)
        mask = Image.new("L", (80, 80))
        ImageDraw.Draw(mask).text((15, 12), char, font=font, fill=255)
        ink = mask.crop(mask.getbbox()) if mask.getbbox() else mask
        ink.thumbnail((30, 30), Image.Resampling.LANCZOS)
        cell = Image.new("L", (CELL, CELL))
        cell.paste(ink, ((CELL - ink.width) // 2, (CELL - ink.height) // 2))
        pixels = np.asarray(cell)
    return pixels.tobytes()


@lru_cache(maxsize=20000)
def word(text):
    # Invisible formatting controls do not constitute spatial word boundaries.
    return b"".join(part for ch in text if any(part := glyph(ch)))


def runs(text):
    return [w for part in text.split() if (w := word(part))]


def page(row):
    rows = read_runs(picture(runs(row["source"])))
    return row_picture([runs(row["head"])] + rows)


def silver(row):
    lo, hi = row["span"]
    return row["source"][lo:hi]


def development(start=0, count=24):
    rows = sorted(
        (r for r in records(DATA) if r["split"] == "development"),
        key=lambda r: sha256(
            ("natural-reason-writer-1|" + r["source_sha"]).encode()
        ).digest(),
    )
    families, chosen = set(), []
    for r in rows:
        if r["family"] not in families:
            chosen.append(r)
            families.add(r["family"])
        if len(chosen) == start + count:
            return chosen[start:]
    raise ValueError("Insufficient distinct development families")
