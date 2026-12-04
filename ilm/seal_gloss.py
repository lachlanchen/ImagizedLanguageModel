"""Optical inputs and compact lexical targets for the seal dictionary reader."""
from hashlib import sha256
from io import BytesIO
import re

import numpy as np
from PIL import Image


OPENING = re.compile(r"^([\u3007\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]{1,4}也)。")
SIDE = 48


def short_gloss(text):
    match = OPENING.match(text)
    return match.group(1) if match else None


def canonical(image):
    """Return contiguous 48×48 uint8, 1 = ink. Accept PNG/JPEG bytes or a PIL image."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(BytesIO(image)) as decoded:
            return canonical(decoded)
    gray = np.asarray(image.convert("L"))
    counts = np.bincount(gray.ravel(), minlength=256)
    weights = counts.cumsum(dtype=np.float64)
    moments = (counts * np.arange(256)).cumsum(dtype=np.float64)
    denominator = weights * (weights[-1] - weights)
    scores = np.full(256, -1.0)
    valid = denominator > 0
    scores[valid] = (moments[-1] * weights[valid] - moments[valid] * weights[-1]) ** 2 / denominator[valid]
    threshold = int(scores.argmax()) if valid.any() else 127
    ink = Image.fromarray(np.asarray(gray <= threshold, dtype=np.uint8) * 255)
    canvas = np.zeros((SIDE, SIDE), dtype=np.uint8)
    box = ink.getbbox()
    if box:
        crop = ink.crop(box)
        scale = 42 / max(crop.size)
        width, height = (max(1, round(d * scale)) for d in crop.size)
        fitted = crop.resize((width, height), Image.Resampling.LANCZOS)
        left, top = (SIDE - width) // 2, (SIDE - height) // 2
        canvas[top:top+height, left:left+width] = np.asarray(fitted) >= 128
    return canvas


def canonical_sha(image):
    return sha256(canonical(image).tobytes()).hexdigest()


def atlas_image(bits):
    foreground = np.unpackbits(np.frombuffer(bits, dtype=np.uint8)).reshape(64, 64)
    return Image.fromarray((1 - foreground) * 255)


def optical(mask):
    """Pool ink and unsigned gradient directions in a 6×6 grid of eight-pixel cells."""
    values = mask.astype(np.float32)
    gy, gx = np.gradient(values)
    magnitude = np.hypot(gy, gx)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    bins = np.minimum((angle * (8 / np.pi)).astype(int), 7)
    def pool(field):
        return field.reshape(6, 8, 6, 8).sum(axis=(1, 3)).ravel()
    occupancy = pool(values)
    edges = np.concatenate([pool(magnitude * (bins == k)) for k in range(8)])
    def unit(vector):
        return vector / max(np.linalg.norm(vector), 1e-12)
    return unit(np.concatenate([unit(occupancy), unit(edges)])).astype(np.float32)
