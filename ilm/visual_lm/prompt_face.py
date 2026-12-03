"""Match aligned question ink to an unlabelled bank of native glyph images."""

from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def descriptor(tile):
    rows, cols = np.nonzero(tile)
    if not len(rows):
        return np.zeros(28 * 28, dtype=np.float32)
    ink = Image.fromarray(tile[rows.min():rows.max() + 1, cols.min():cols.max() + 1])
    scale = 28 / max(ink.size)
    w, h = [max(1, round(side * scale)) for side in ink.size]
    frame = np.zeros((28, 28), dtype=np.float32)
    x, y = (28 - w) // 2, (28 - h) // 2
    frame[y:y+h, x:x+w] = np.asarray(ink.resize((w, h), Image.Resampling.BILINEAR))
    smooth = gaussian_filter(frame, sigma=1).ravel()
    return smooth / max(np.linalg.norm(smooth), 1e-12)


class PromptFaceNormalizer:
    def __init__(self, glyphs):
        if glyphs.dtype != np.uint8 or glyphs.ndim != 3 or glyphs.shape[1:] != (32, 32) or not len(glyphs):
            raise ValueError("Expected nonempty bank of 32 by 32 grayscale ink tiles")
        self.bank = np.ascontiguousarray(glyphs).copy()
        self.exact = {tile.tobytes() for tile in self.bank}
        self.features = np.stack([descriptor(tile) for tile in self.bank])
        self._match = lru_cache(maxsize=8192)(self._match_uncached)

    def _match_uncached(self, raw):
        tile = np.frombuffer(raw, dtype=np.uint8).reshape(32, 32)
        if raw in self.exact or not tile.any():
            return tile
        scores = self.features @ descriptor(tile)
        best = int(scores.argmax())
        return self.bank[best] if scores[best] >= 0.75 else tile

    def __call__(self, cells):
        if cells.dtype != np.uint8 or cells.ndim != 3 or cells.shape[1:] != (32, 32):
            raise ValueError("Expected an aligned uint8 question strip")
        if not len(cells):
            return cells.copy()
        return np.stack([self._match(tile.tobytes()) for tile in cells])
