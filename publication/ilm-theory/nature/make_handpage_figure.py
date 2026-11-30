"""Figure: a page of real handwriting read by the working tool. Held-out text; every
character that the handwriting set has is shown as one of its test samples (drawn by
a fixed seed), the rest in print. Under each line: what `ilm.reader read --memory`
returns. Blue: right. Orange: wrong, with the true character above in grey.
Writes figures/handpage.png and figures/handpage.json.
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
import e33_one_layer as e33  # noqa: E402
from ilm.reader import Reader  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
WINDOW, CHARS, COLS, SEED, S = 30, 96, 24, 20261144, 2


def main():
    r = Reader.load(ROOT / "models/reader_zh")
    dev = np.load(ROOT / "data/zh_glyph/dev.npy").astype(np.int64)
    hc, hl, hr = e33.handwriting()
    test_of = {}
    for i in np.flatnonzero(hr == e33.TEST):
        test_of.setdefault(int(hl[i]), []).append(i)
    rng = np.random.default_rng(SEED)
    ids = np.array([i for i in dev[WINDOW * 64 + 1 : WINDOW * 64 + 400] if r.vocab[i].strip()])[:CHARS]
    cells, canon = [], r.cells()
    hand = 0
    for c in ids:
        if int(c) in test_of:
            cells.append(hc[rng.choice(test_of[int(c)])])
            hand += 1
        else:
            cells.append(canon[int(c)])
    rows = CHARS // COLS
    page = np.zeros((rows * 32, COLS * 32), np.uint8)
    for k, cell in enumerate(cells):
        rr, cc = divmod(k, COLS)
        page[rr * 32 : (rr + 1) * 32, cc * 32 : (cc + 1) * 32] = cell
    tmp = HERE / "figures/_handpage_input.png"
    Image.fromarray(255 - page).save(tmp)
    read = r.read_page(tmp, memory=ROOT / "models/eye_memory_zh").ljust(CHARS)
    plain = r.read_page(tmp).ljust(CHARS)
    tmp.unlink()
    truth = r.decode(ids)
    tile = 32 * S
    font, small = ImageFont.truetype(FONT, 40, index=2), ImageFont.truetype(FONT, 18, index=2)
    row_h = tile + 62
    sheet = Image.new("RGB", (COLS * tile + 16, rows * row_h + 12), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for k in range(CHARS):
        rr, cc = divmod(k, COLS)
        x0, y0 = 8 + cc * tile, 6 + rr * row_h
        sheet.paste(Image.fromarray(255 - cells[k]).resize((tile, tile), Image.LANCZOS).convert("RGB"), (x0, y0))
        ok = read[k] == truth[k]
        d.text((x0 + 10, y0 + tile - 2), read[k], font=font, fill=(8, 48, 107) if ok else (201, 84, 26))
        if not ok:
            d.text((x0 + 44, y0 + tile + 30), truth[k], font=small, fill=(140, 140, 140))
    sheet.save(HERE / "figures/handpage.png")
    acc = lambda a: float(np.mean([x == y for x, y in zip(a, truth)]))
    out = dict(characters=CHARS, handwritten_cells=hand, read_right_with_stored_examples=acc(read), read_right_from_print_alone=acc(plain), truth=truth, read=read)
    (HERE / "figures/handpage.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(sheet.size, {k: v for k, v in out.items() if k not in ("truth", "read")})


if __name__ == "__main__":
    main()
