"""Figure: meaning images of related characters, from counts alone (E25 files).

Each tile is the 32x32 meaning image of one character: its positive pointwise
mutual information with the 1,024 most frequent characters, laid out on a grid
ordered by the anchors' own first two principal components.
Writes figures/meaning_images.png and figures/meaning_images.json (similarities).
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROWS = ["河江湖海", "鐵鋼銅銀", "說講讀寫", "病疫症毒", "馬牛羊鳥", "東南西北"]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
S, PAD, LAB = 4, 10, 44


def main():
    z = np.load(ROOT / "references/evidence/e25_meaning_in_shape/meaning_images.npz")
    omega = json.loads((ROOT / "data/zh_glyph/omega.json").read_text())["omega"]
    row = {omega[c]: k for k, c in enumerate(z["chars"])}
    img, grid = z["images"].astype(np.float32), z["layout"]
    font = ImageFont.truetype(FONT, 34, index=2)
    tile = 32 * S
    W = PAD + 4 * (LAB + tile + PAD)
    sheet = Image.new("RGB", (W, PAD + len(ROWS) * (tile + PAD)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    lo, hi = np.array([247, 251, 255], np.float32), np.array([8, 48, 107], np.float32)
    sims = {}
    for r, chars in enumerate(ROWS):
        vecs = []
        for k, c in enumerate(chars):
            if c not in row:
                continue
            v = img[row[c]]
            vecs.append(v / max(np.linalg.norm(v), 1e-9))
            t = np.clip(v[grid].reshape(32, 32) / 6.0, 0, 1)[..., None]
            rgb = (lo + (hi - lo) * t).astype(np.uint8)
            x0, y0 = PAD + k * (LAB + tile + PAD), PAD + r * (tile + PAD)
            d.text((x0 + 4, y0 + tile // 2 - 22), c, font=font, fill=(20, 27, 44))
            sheet.paste(Image.fromarray(rgb).resize((tile, tile), Image.NEAREST), (x0 + LAB, y0))
        V = np.stack(vecs)
        sims[chars] = float((V @ V.T)[np.triu_indices(len(V), 1)].mean())
    allv = np.stack([img[row[c]] / max(np.linalg.norm(img[row[c]]), 1e-9) for chars in ROWS for c in chars if c in row])
    labels = np.array([r for r, chars in enumerate(ROWS) for c in chars if c in row])
    full = allv @ allv.T
    across = float(full[labels[:, None] != labels[None, :]].mean())
    sheet.save(HERE / "figures/meaning_images.png")
    (HERE / "figures/meaning_images.json").write_text(json.dumps(dict(within_row_cosine=sims, across_rows_cosine=across), indent=1, ensure_ascii=False) + "\n")
    print(sheet.size, {k: round(v, 3) for k, v in sims.items()}, "across", round(across, 3))


if __name__ == "__main__":
    main()
