"""E17 (references/cross_era_protocol.md): EVOBC images as 32x32 cells.

Every image gets the same preprocessing: grayscale (transparency on white),
ink made bright (polarity from the border, then flipped when the cropped block
is mostly ink, as in a rubbing with a paper margin), contrast stretched,
cropped to the ink's bounding box, padded to a square, resized to 28x28 and
centred in 32x32.
Modern forms are Noto Sans CJK SC cells, rendered as in E4.
Writes data/evobc/{cells,char,era,modern,modern_ok,fold}.npy, chars.json and
references/evidence/e17_cross_era/data.json. The images are not redistributed.
"""

import hashlib
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_zh_glyph import FONT, FONT_INDEX  # noqa: E402

RAW = ROOT / "data/raw/evobc/Data-EN"
OUT = ROOT / "data/evobc"
EVID = ROOT / "references/evidence/e17_cross_era"
ERAS = ["oracle bone", "bronze", "seal", "Spring and Autumn", "Warring States", "clerical"]


def cell(path):
    try:
        im = Image.open(path)
        if im.mode != "RGB":
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        g = np.asarray(im.convert("L"), np.float32)
    except Exception:
        return np.zeros((32, 32), np.uint8)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    ink = g if np.median(border) < 128 else 255 - g  # ink bright
    lo, hi = np.percentile(ink, 5), np.percentile(ink, 99.5)
    ink = np.clip((ink - lo) / max(hi - lo, 1.0), 0, 1)
    mask = ink > 0.5
    if mask.sum() >= 4:
        ys, xs = np.nonzero(mask)
        ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    # a rubbing with a paper margin: the cropped block is mostly "ink", so the sign is the light part
    if (ink > 0.5).mean() > 0.5:
        ink = 1.0 - ink
        mask = ink > 0.5
        if mask.sum() >= 4:
            ys, xs = np.nonzero(mask)
            ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = ink.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = ink
    small = np.asarray(Image.fromarray((sq * 255).astype(np.uint8)).resize((28, 28), Image.BILINEAR))
    out = np.zeros((32, 32), np.uint8)
    out[2:30, 2:30] = small
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    lst = json.loads((RAW / "List_of_EVOBC.json").read_text(encoding="utf-8"))
    chars = [e["Character"] for e in lst]
    paths, cid, era = [], [], []
    for k, e in enumerate(lst):
        for i in e["images"]:
            paths.append(str(RAW / "EVOBC" / e["ID"] / i["file"]))
            cid.append(k)
            era.append(i["era"])
    with Pool(2) as pool:
        cells = np.stack(pool.map(cell, paths, chunksize=512))
    # modern cells with the E4 renderer
    from prepare_zh_glyph import render

    modern, missing = render(chars)
    blank = modern.reshape(len(chars), -1).max(1) == 0
    ok = ~(missing | blank)
    fold = np.array([int(hashlib.sha256(f"e17/{c}".encode()).hexdigest()[:8], 16) % 2 for c in chars], np.int8)
    empty = cells.reshape(len(cells), -1).max(1) == 0
    np.save(OUT / "cells.npy", cells)
    np.save(OUT / "char.npy", np.array(cid, np.int32))
    np.save(OUT / "era.npy", np.array(era, np.int8))
    np.save(OUT / "modern.npy", modern)
    np.save(OUT / "modern_ok.npy", ok)
    np.save(OUT / "fold.npy", fold)
    (OUT / "chars.json").write_text(json.dumps(chars, ensure_ascii=False))
    cid, era = np.array(cid), np.array(era)
    rec = dict(protocol="references/cross_era_protocol.md", licence="CC BY-NC-SA 4.0 (images not redistributed)",
               zip_sha256="c241a53b4409be003d85a1ad6685a5bed64402a5d79f23d44f219d2869cb3c72",
               images=int(len(cells)), unreadable_or_empty=int(empty.sum()), characters=len(chars),
               modern_glyph_available=int(ok.sum()), font=str(FONT), font_index=FONT_INDEX,
               per_era={ERAS[k]: dict(images=int((era == k).sum()), characters=int(len(np.unique(cid[era == k]))),
                                      characters_with_modern=int(len(np.unique(cid[(era == k) & ok[cid]]))))
                        for k in range(6)},
               fold_sizes={str(k): int(((fold == k) & ok).sum()) for k in (0, 1)},
               cells_sha256=hashlib.sha256(cells.tobytes()).hexdigest())
    (EVID / "data.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(rec, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
