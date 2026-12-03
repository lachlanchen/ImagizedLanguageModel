"""Native 32-pixel glyph pages for Duan's lemmata and commentary.

A tile key is SHA-256 of 1,024 row-major uint8 ink intensities (zero is
background). PNGs use the opposite grayscale convention, black ink on white.
A uniform mid-gray cell-high strip divides clauses. Wrapping has no meaning.
This module performs no font or text lookup.
"""

from functools import lru_cache
from hashlib import sha256

import numpy as np
from PIL import Image

CELL, COLUMNS, RULE = 32, 32, 127
MAX_CLAUSES, MAX_CLAUSE, MAX_NOTE = 12, 96, 256


@lru_cache(maxsize=16384)
def tile_key(ink):
    if len(ink) != CELL * CELL or not any(ink):
        raise ValueError("Expected one nonempty 32 by 32 ink tile")
    if ink == bytes([255 - RULE]) * (CELL * CELL):
        raise ValueError("This uniform tile is reserved for clause rules")
    return sha256(ink).hexdigest()


def _pack(groups, palette, limit):
    if not groups or any(not 1 <= len(g) <= limit for g in groups):
        raise ValueError("Empty or overlong glyph sequence")
    width = min(COLUMNS, max(map(len, groups)))
    height = sum((len(g) + width - 1) // width for g in groups) + len(groups) - 1
    gray = np.full((height, CELL, width, CELL), 255, dtype=np.uint8)
    y = 0
    for i, group in enumerate(groups):
        if i:
            gray[y] = RULE
            y += 1
        for pos, key in enumerate(group):
            ink = palette[key]
            if tile_key(ink) != key:
                raise ValueError("Palette address differs from ink")
            tile = np.frombuffer(ink, dtype=np.uint8).reshape(CELL, CELL)
            gray[y + pos // width, :, pos % width, :] = 255 - tile
        y += (len(group) + width - 1) // width
    return Image.fromarray(gray.reshape(height * CELL, width * CELL))


def pack_page(clauses, palette):
    if not 1 <= len(clauses) <= MAX_CLAUSES:
        raise ValueError("Expected between one and twelve candidate clauses")
    return _pack(clauses, palette, MAX_CLAUSE)


def pack_note(query, palette):
    return _pack([query], palette, MAX_NOTE)


def pack_reply(clause, palette):
    return _pack([clause], palette, MAX_CLAUSE)


def _read(image, *, page, limit):
    width, height = image.size
    if image.mode != "L" or not width or not height or width % CELL or height % CELL:
        raise ValueError("Expected a grayscale image on a 32-pixel grid")
    strips = np.asarray(image).reshape(height // CELL, CELL, width // CELL, CELL)
    groups, group, palette = [], [], {}
    for strip in strips:
        if np.all(strip == RULE):
            if not page or not group:
                raise ValueError("Unexpected or adjacent clause rules")
            groups.append(tuple(group))
            group = []
            continue
        tiles = strip.transpose(1, 0, 2)
        occupied = np.any(tiles != 255, axis=(1, 2))
        n = int(occupied.sum())
        if not n or not occupied[:n].all():
            raise ValueError(
                "Expected contiguous nonempty glyph cells and right padding"
            )
        for tile in tiles[:n]:
            ink = (255 - tile).tobytes()
            key = tile_key(ink)
            group.append(key)
            palette[key] = ink
        if len(group) > limit:
            raise ValueError("Overlong pictured sequence")
    if not group or len(groups) >= MAX_CLAUSES:
        raise ValueError("Empty final group or too many clauses")
    groups.append(tuple(group))
    return groups, palette


def read_page(image):
    return _read(image, page=True, limit=MAX_CLAUSE)


def read_note(image):
    groups, palette = _read(image, page=False, limit=MAX_NOTE)
    return groups[0], palette


def read_reply(image):
    groups, palette = _read(image, page=False, limit=MAX_CLAUSE)
    return groups[0], palette


def reply_from_page(image, index):
    clauses, palette = read_page(image)
    if not 0 <= index < len(clauses):
        raise IndexError("Clause index outside the pictured page")
    return pack_reply(clauses[index], palette)
