"""Figure: what the eye does to one character in eight forms. Rows: the cell as
written; the cell in cumulative-ink coordinates; its stroke directions (hue is the
direction, brightness the strength). Under each form: its similarity to the
canonical printed form, in raw pixels and as the eye describes it.
Writes figures/eye.png and figures/eye.json. No trained weight is involved.
"""

import colorsys
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e30_font_independent_layer as e30  # noqa: E402
from ilm.eye import Eye  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CHARS = "明高"
FORMS = [("Noto Sans Regular", "print (the form\nthe model knows)"), ("Noto Sans Bold", "bold"), ("Noto Serif Regular", "serif"), ("LXGW WenKai", "regular script"),
         ("ZCOOL KuaiLe", "rounded"), ("ZCOOL QingKe HuangYou", "condensed"), ("Ma Shan Zheng", "brush"), ("hand", "a person's hand")]
SHORT = ["print", "bold", "serif", "script", "round", "narrow", "brush", "hand"]  # on the sheet; the caption names the forms in full
S, PAD, LAB = 3, 12, 150  # the sheet is set 72 mm wide: its lettering must stay above 5 pt there


def main():
    Z = ROOT / "data/zh_glyph"
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    canonical = np.load(Z / "glyphs.npy")
    cells, has = e30.render_faces(omega, canonical)
    design = json.loads((ROOT / "references/evidence/e39_reading_eye/design.json").read_text())["chosen"]
    eye = Eye(**design)
    hc, hl, hs = np.load(ROOT / "data/hand/cells.npy"), np.load(ROOT / "data/hand/char.npy"), np.load(ROOT / "data/hand/sample.npy")
    tile = 32 * S
    small = ImageFont.truetype(FONT, 27, index=2)
    W = PAD + LAB + len(FORMS) * (tile + PAD)
    block = 3 * (tile + 4) + 3 * 36 + 6
    sheet = Image.new("RGB", (W, PAD + len(CHARS) * (block + PAD)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    hues = np.array([colorsys.hsv_to_rgb(k / 8, 0.85, 1.0) for k in range(8)], np.float32)
    out = []
    for r, ch in enumerate(CHARS):
        c = omega.index(ch)
        y0 = PAD + r * (block + PAD)
        for k, t in enumerate(("as written", "ink frame", "strokes")):
            d.text((PAD, y0 + k * (tile + 4) + tile // 2 - 18), t, font=small, fill=(90, 98, 115))
        for k, t in enumerate(("form", "pixels", "eye")):
            d.text((PAD, y0 + 3 * (tile + 4) + k * 36), t, font=small, fill=(90, 98, 115))
        ref_raw = F.normalize(torch.from_numpy(canonical[c : c + 1]).float().flatten(1), dim=-1)
        ref_eye = eye.describe(canonical[c : c + 1])
        row = dict(character=ch, forms=[])
        for j, (name, label) in enumerate(FORMS):
            if name == "hand":
                pick = np.flatnonzero((hl == c) & (hs == 50))  # a test sample (numbers 44 to 60)
                cell = hc[pick[0]]
            else:
                assert has[name][c], (name, ch)
                cell = cells[name][c]
            x = torch.from_numpy(cell.astype(np.float32) / 255)[None]
            framed = eye.frame(x)
            planes = eye.planes(framed)[0].numpy()
            rgb = np.clip((planes[..., None] * hues[:, None, None, :]).sum(0) / max(planes.sum(0).max(), 1e-6), 0, 1)
            x0 = PAD + LAB + j * (tile + PAD)
            for k, img in enumerate((255 - cell, (255 * (1 - framed[0].numpy().clip(0, 1))).astype(np.uint8), (255 * (1 - (1 - rgb) * 0 - (1 - rgb.max(-1, keepdims=True)) * 0)).astype(np.uint8))):
                if k == 2:
                    img = (255 * (1 - rgb.max(-1, keepdims=True) + rgb * rgb.max(-1, keepdims=True))).clip(0, 255).astype(np.uint8)
                    im = Image.fromarray(img, "RGB")
                else:
                    im = Image.fromarray(img).convert("RGB")
                sheet.paste(im.resize((tile, tile), Image.NEAREST if k == 0 else Image.BILINEAR), (x0, y0 + k * (tile + 4)))
            raw = float((F.normalize(torch.from_numpy(cell[None]).float().flatten(1), dim=-1) @ ref_raw.T)[0, 0])
            seen = float((eye.describe(cell[None]) @ ref_eye.T)[0, 0])
            for k, t in enumerate((SHORT[j], f"{raw:.2f}", f"{seen:.2f}")):
                d.text((x0 + tile // 2, y0 + 3 * (tile + 4) + k * 36), t, font=small, fill=(20, 27, 44), anchor="ma")
            row["forms"].append(dict(form=label.replace("\n", " "), pixel_similarity=round(raw, 3), eye_similarity=round(seen, 3)))
        out.append(row)
    sheet.save(HERE / "figures/eye.png")
    (HERE / "figures/eye.json").write_text(json.dumps(dict(design=design, characters=out), indent=1, ensure_ascii=False) + "\n")
    print(sheet.size)
    for row in out:
        print(row["character"], [(f["form"][:10], f["pixel_similarity"], f["eye_similarity"]) for f in row["forms"]])


if __name__ == "__main__":
    main()
