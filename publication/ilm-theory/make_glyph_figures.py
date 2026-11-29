"""Original-pixel panels for the ILM theory companion.

Every panel is produced by the deployed English reader's own code
(`ilm.visual_lm.passage_selector.Print`): the 32x32 letter cells it prints,
the coarse 8x8 ink it reads, and the 385-number run descriptor it attends over.
No pixel is drawn by hand. Usage (from the repository root):

    python3 publication/ilm-theory/make_glyph_figures.py

Writes PNG panels, a TikZ bin-layout table and a JSON receipt to
publication/ilm-theory/figures/.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ilm.visual_lm.passage_selector import ALPHABET, Print  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
SCALE_CELL = 4  # 32x32 cell -> 128x128 px
SCALE_COARSE = 16  # 8x8 coarse ink -> 128x128 px
GAP = 6


def ids(word):
    return tuple(ALPHABET.index(c) + 1 for c in word)


def cell_images(face, word):
    """The exact printed cells (1 = ink) for each letter of `word`."""
    packed = face.pixels(ids(word))
    return [np.unpackbits(p).reshape(32, 32).astype(np.float32) for p in packed]


def coarse_images(face, word):
    """The coarse 8x8 ink the reader actually receives for each letter."""
    return [face.coarse[k].reshape(8, 8) for k in ids(word)]


def descriptor_panels(face, word):
    """First, last and the four bin means, as 8x8 images, plus the raw vector."""
    d = face.descriptor(ids(word))
    panels = [d[64 * i : 64 * (i + 1)].reshape(8, 8) for i in range(6)]
    return panels, d


def to_gray(a, vmax):
    """Ink 0..vmax -> white..black."""
    g = 255 - np.clip(a / vmax, 0, 1) * 255
    return g.astype(np.uint8)


def strip(panels, scale, vmax, gap=GAP, sep_after=None):
    h = panels[0].shape[0] * scale
    w = panels[0].shape[1] * scale
    extra = gap * 3 if sep_after is not None else 0
    total = len(panels) * w + (len(panels) - 1) * gap + extra
    canvas = np.full((h, total), 255, np.uint8)
    x = 0
    for i, p in enumerate(panels):
        g = np.kron(to_gray(p, vmax), np.ones((scale, scale), np.uint8))
        canvas[:, x : x + w] = g
        # thin frame so empty regions stay visible
        canvas[0, x : x + w] = 160
        canvas[-1, x : x + w] = 160
        canvas[:, x] = 160
        canvas[:, x + w - 1] = 160
        x += w + gap
        if sep_after is not None and i == sep_after:
            x += gap * 3
    return canvas


def save(canvas, name):
    Image.fromarray(canvas).save(OUT / name, optimize=True)
    return hashlib.sha256((OUT / name).read_bytes()).hexdigest()


def bin_layout_tex(path):
    """TikZ table: which letters each of the four descriptor bins averages."""

    def bins(n):
        out = []
        for b in range(4):
            s = b * n // 4
            out.append((s, max(s + 1, (b + 1) * n // 4)))
        return out

    colors = ["binA", "binB", "binC", "binD"]
    lines = []
    for n in range(1, 24):
        y = -(n - 1) * 0.36
        lines.append(f"\\node[anchor=east,font=\\scriptsize] at (-0.15,{y:.2f}) {{{n}}};")
        # The first and last letters are stored separately, so a bin loses
        # order exactly among its interior letters when it holds two or more.
        merged = set()
        for s, e in bins(n):
            interior = [i for i in range(s, e) if 0 < i < n - 1]
            if len(interior) >= 2:
                merged.update(interior)
        owner = {}
        for b, (s, e) in enumerate(bins(n)):
            for i in range(s, e):
                owner.setdefault(i, b)
        for i in range(n):
            x = i * 0.36
            style = colors[owner[i]]
            lines.append(
                f"\\fill[{style}] ({x:.2f},{y - 0.15:.2f}) rectangle ({x + 0.3:.2f},{y + 0.15:.2f});"
            )
            if i in merged:
                lines.append(
                    f"\\draw[very thick,black] ({x:.2f},{y - 0.15:.2f}) rectangle ({x + 0.3:.2f},{y + 0.15:.2f});"
                )
    path.write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    face = Print()
    receipt = {"font_sha256": hashlib.sha256(Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").read_bytes()).hexdigest()}

    # 1. Visual isomers: identical reader input for two different words.
    pairs = [("sacred", "scared"), ("silver", "sliver"), ("soldier", "solider")]
    receipt["isomers"] = {}
    for a, b in pairs:
        pa, da = descriptor_panels(face, a)
        pb, db = descriptor_panels(face, b)
        receipt["isomers"][f"{a}/{b}"] = {
            "cells_identical": bool(all(np.array_equal(x, y) for x, y in zip(cell_images(face, a), cell_images(face, b)))),
            "descriptor_max_abs_difference": float(np.abs(da - db).max()),
        }
        if a == "sacred":
            vmax = max(c.max() for c in coarse_images(face, a))
            receipt["isomers"][f"{a}/{b}"]["files"] = {
                "cells_a": save(strip(cell_images(face, a), SCALE_CELL, 1.0), "cells_sacred.png"),
                "cells_b": save(strip(cell_images(face, b), SCALE_CELL, 1.0), "cells_scared.png"),
                "coarse_a": save(strip(coarse_images(face, a), SCALE_COARSE, vmax), "coarse_sacred.png"),
                "coarse_b": save(strip(coarse_images(face, b), SCALE_COARSE, vmax), "coarse_scared.png"),
                "desc_a": save(strip(pa, SCALE_COARSE, vmax, sep_after=1), "desc_sacred.png"),
                "desc_b": save(strip(pb, SCALE_COARSE, vmax, sep_after=1), "desc_scared.png"),
            }

    # 2. Superposed ink forgets order: "on" and "no" give one plate.
    o, n = cell_images(face, "on")
    plate_on = o + n
    plate_no = n + o
    receipt["superposition"] = {
        "plates_identical": bool(np.array_equal(plate_on, plate_no)),
        "max_ink_per_pixel": float(plate_on.max()),
        "files": {
            "layers": save(strip([o, n], SCALE_CELL, 1.0), "layers_on.png"),
            "plate_on": save(strip([plate_on], SCALE_CELL, 2.0), "plate_on.png"),
            "plate_no": save(strip([plate_no], SCALE_CELL, 2.0), "plate_no.png"),
            "tiled_on": save(strip([np.concatenate([o, n], 1)], SCALE_CELL, 1.0), "tiled_on.png"),
            "tiled_no": save(strip([np.concatenate([n, o], 1)], SCALE_CELL, 1.0), "tiled_no.png"),
        },
    }

    # 3. Bin layout for every run length the reader accepts.
    bin_layout_tex(OUT / "bin_layout.tex")
    receipt["bin_layout_sha256"] = hashlib.sha256((OUT / "bin_layout.tex").read_bytes()).hexdigest()

    (OUT / "glyph_figures_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
