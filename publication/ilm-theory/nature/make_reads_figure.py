"""Figure: what the eye reads. Fourteen test images each of real handwriting, oracle-bone
and seal script, drawn by a fixed seed (not chosen by outcome), with the character the
eye names from one stored mean per sign (no context, no trained weight). Dark blue:
right. Orange: wrong, with the true character beside it in grey.
Writes figures/reads.png and figures/reads.json.
"""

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
import e33_one_layer as e33  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
N, S, PAD, LAB, SEED = 14, 3, 8, 150, 20261139


def main():
    torch.set_num_threads(2)
    Z = ROOT / "data/zh_glyph"
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    canonical = np.load(Z / "glyphs.npy")
    eye = Eye(**json.loads((ROOT / "references/evidence/e39_reading_eye/design.json").read_text())["chosen"])
    hc, hl, hr = e33.handwriting()
    tc, tl, te, tr = e33.historic(omega)
    kinds = [("a person's hand", hc, hl.astype(np.int64), hr), ("oracle bone,\nabout 1200 BC", tc[te == 0], tl[te == 0].astype(np.int64), tr[te == 0]),
             ("seal script,\nabout 200 BC", tc[te == 2], tl[te == 2].astype(np.int64), tr[te == 2])]
    protos, labels = [eye.describe(canonical)], [np.arange(len(omega))]
    for _, cells, lab, role in kinds:  # one stored mean per sign per kind of writing, from the training images
        m = role == e33.TRAIN
        feats, l = eye.describe(cells[m]).numpy(), lab[m]
        order = np.argsort(l, kind="stable")
        cut = np.flatnonzero(np.r_[True, l[order][1:] != l[order][:-1]])
        protos.append(F.normalize(torch.from_numpy(np.add.reduceat(feats[order], cut, axis=0)), dim=-1))
        labels.append(l[order][cut])
    memory, memory_label = torch.cat(protos), np.concatenate(labels)
    tile = 32 * S
    big, small = ImageFont.truetype(FONT, 44, index=2), ImageFont.truetype(FONT, 17, index=2)
    grey = ImageFont.truetype(FONT, 24, index=2)
    row_h = tile + 64
    sheet = Image.new("RGB", (PAD + LAB + N * (tile + PAD), PAD + len(kinds) * (row_h + PAD)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    rng = np.random.default_rng(SEED)
    out = []
    for r, (name, cells, lab, role) in enumerate(kinds):
        test = np.flatnonzero(role == e33.TEST)
        pick = np.sort(rng.choice(test, N, replace=False))
        cand, _ = nearest(eye.describe(cells[pick]), memory, labels=memory_label)
        y0 = PAD + r * (row_h + PAD)
        d.multiline_text((PAD, y0 + 20), name, font=small, fill=(60, 70, 90), spacing=3)
        d.text((PAD, y0 + tile + 18), "the model reads", font=small, fill=(110, 118, 135))
        right = 0
        for k, (i, c) in enumerate(zip(pick, cand[:, 0])):
            x0 = PAD + LAB + k * (tile + PAD)
            sheet.paste(Image.fromarray(255 - cells[i]).resize((tile, tile), Image.NEAREST).convert("RGB"), (x0, y0))
            ok = int(c) == int(lab[i])
            right += ok
            d.text((x0 + 4, y0 + tile + 2), omega[int(c)], font=big, fill=(8, 48, 107) if ok else (201, 84, 26))
            if not ok:
                d.text((x0 + 58, y0 + tile + 24), omega[int(lab[i])], font=grey, fill=(150, 150, 150))
        out.append(dict(kind=name.replace("\n", " "), shown=N, right=right, all_test_images_right=None))
    sheet.save(HERE / "figures/reads.png")
    (HERE / "figures/reads.json").write_text(json.dumps(dict(seed=SEED, rows=out), indent=1) + "\n")
    print(sheet.size, out)


if __name__ == "__main__":
    main()
