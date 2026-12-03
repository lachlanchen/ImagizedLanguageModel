"""Figure 1a: one sign across seven stages, from the dataset's own bitmaps.

For each character and stage the image shown is the medoid: the image most like
the others of that stage (blurred-pixel cosine), so the choice is by rule.
Writes figures/lineage.png and figures/lineage.json (which glyph ids were used).
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilm import etym  # noqa: E402

HERE = Path(__file__).resolve().parent
CHARS = ["馬", "車", "魚", "鳥", "水", "月", "人", "王"]  # each is attested in all six stages
STAGES = ["oracle", "bronze", "spring_autumn", "warring_states", "seal", "clerical"]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CELL, PAD = 128, 10


def medoid(bits):
    x = uniform_filter(bits.astype(np.float32), size=(1, 3, 3)).reshape(len(bits), -1)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return int((x @ x.T).mean(1).argmax())


def main():
    font = ImageFont.truetype(FONT, 96, index=2)
    W = len(STAGES) + 1
    sheet = Image.new("L", (W * (CELL + PAD) + PAD, len(CHARS) * (CELL + PAD) + PAD), 255)
    used = {}
    for r, c in enumerate(CHARS):
        g = etym.glyphs(char=c)
        stages = np.array(g["stage"])
        for k, s in enumerate(STAGES):
            idx = np.flatnonzero(stages == s)
            x0, y0 = PAD + k * (CELL + PAD), PAD + r * (CELL + PAD)
            if len(idx) == 0:
                continue
            m = idx[medoid(g["bits"][idx])]
            tile = Image.fromarray(((1 - g["bits"][m]) * 255).astype(np.uint8)).resize((CELL, CELL), Image.NEAREST)
            sheet.paste(tile, (x0, y0))
            used[f"{c}:{s}"] = dict(glyph_id=g["glyph_id"][m], images_in_stage=int(len(idx)))
        tile = Image.new("L", (CELL, CELL), 255)
        d = ImageDraw.Draw(tile)
        box = d.textbbox((0, 0), c, font=font)
        d.text(((CELL - box[2] - box[0]) // 2, (CELL - box[3] - box[1]) // 2), c, font=font, fill=0)
        sheet.paste(tile, (PAD + len(STAGES) * (CELL + PAD), PAD + r * (CELL + PAD)))
    (HERE / "figures").mkdir(exist_ok=True)
    sheet.save(HERE / "figures/lineage.png")
    (HERE / "figures/lineage.json").write_text(json.dumps(used, indent=1, ensure_ascii=False) + "\n")
    print(sheet.size, len(used))


if __name__ == "__main__":
    main()
