"""Figure: the page as one image (E34). For three development passages: the text,
its 64x64 page image, and the characters the image calls for that the passage has
not yet used. Counting only. Writes figures/page_images.png and figures/page_images.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
import e34_page_image as e34  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
WINDOWS, S, PAD, TEXT_W = (30, 500, 2000), 4, 14, 520


def main():
    Z = ROOT / "data/zh_glyph"
    res = json.loads((ROOT / "references/evidence/e34_page_image/result.json").read_text())
    pick = res["sizes"]["23"]["real"]
    kappa = float(pick["table"].replace("real", ""))
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    train = np.load(Z / "train.npy").astype(np.int64)
    dev = np.load(Z / "dev.npy").astype(np.int64)
    anchors, aidx, N, nh, uni = e34.topic_counts(e14.windows(train), n)
    T = e34.table(N, nh, uni[anchors], kappa)
    A = T - T.mean(0)
    _, _, vt = np.linalg.svd(A, full_matrices=False)  # lay the anchors out by the two main directions of their own rows
    pc = A @ vt[:2].T
    order = np.argsort(pc[:, 0])
    grid = np.concatenate([order[i : i + 64][np.argsort(pc[order[i : i + 64], 1])] for i in range(0, len(order), 64)])
    W = e14.windows(dev)
    han = np.array([len(c) == 1 and 0x4E00 <= ord(c) <= 0x9FFF for c in omega])
    big, small = ImageFont.truetype(FONT, 22, index=2), ImageFont.truetype(FONT, 15, index=2)
    tile = 64 * S
    sheet = Image.new("RGB", (PAD + TEXT_W + PAD + tile + PAD + 330, PAD + len(WINDOWS) * (tile + PAD)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    lo, hi = np.array([247, 251, 255], np.float32), np.array([8, 48, 107], np.float32)
    out = []
    for r, w in enumerate(WINDOWS):
        row = W[w]
        a = aidx[row[1:]]
        hist = np.bincount(a[a >= 0], minlength=e34.A).astype(np.float32)
        page = hist / max(hist.sum(), 1)
        score = page @ T  # fit of every anchor character to the page
        fresh = np.array([c for c in np.argsort(-score) if han[anchors[c]] and hist[c] == 0][:10])
        text = "".join(omega[c] if omega[c].strip() else " " for c in row[1:])
        y0 = PAD + r * (tile + PAD)
        for k in range(0, len(text), 22):
            d.text((PAD, y0 + 6 + (k // 22) * 30), text[k : k + 22], font=big, fill=(20, 27, 44))
        d.text((PAD, y0 + tile - 22), "64 characters of held-out text", font=small, fill=(110, 118, 135))
        t = np.clip(page[grid].reshape(64, 64) / max(page.max(), 1e-9), 0, 1)[..., None] ** 0.5
        sheet.paste(Image.fromarray((lo + (hi - lo) * t).astype(np.uint8)).resize((tile, tile), Image.NEAREST), (PAD + TEXT_W + PAD, y0))
        x1 = PAD + TEXT_W + PAD + tile + PAD
        d.text((x1, y0 + 6), "the page calls for", font=small, fill=(110, 118, 135))
        d.text((x1, y0 + 30), "".join(omega[anchors[c]] for c in fresh[:5]), font=ImageFont.truetype(FONT, 40, index=2), fill=(8, 48, 107))
        d.text((x1, y0 + 84), "".join(omega[anchors[c]] for c in fresh[5:]), font=ImageFont.truetype(FONT, 40, index=2), fill=(8, 48, 107))
        d.text((x1, y0 + tile - 22), "none of them on the page yet", font=small, fill=(110, 118, 135))
        out.append(dict(window=int(w), text=text, called_for="".join(omega[anchors[c]] for c in fresh)))
    sheet.save(HERE / "figures/page_images.png")
    (HERE / "figures/page_images.json").write_text(json.dumps(dict(kappa=kappa, passages=out), indent=1, ensure_ascii=False) + "\n")
    print(sheet.size)
    for o in out:
        print(o["text"][:40], "->", o["called_for"])


if __name__ == "__main__":
    main()
