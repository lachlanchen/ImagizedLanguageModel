"""Figure: the reader getting used to a page (E49), by the working tool. A page of
held-out English (the first 960 characters of the page of E49, 24 lines of 40 cells)
is drawn in three faces the reader has never seen and read by `ilm.reader read` with
models/reader_en. Shown: the first two lines of each page as the reader sees them;
under each cell its first reading and its reading after getting used to the page.
Blue: right. Orange: wrong. Writes figures/decides.png and figures/decides.json.
The faces come from the Google Fonts repository (data/fonts/latin, not committed).
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
from ilm.reader import Reader  # noqa: E402

FACES = [("An italic (IBM Plex Serif Italic)", "IBMPlexSerif-Italic.ttf"), ("A blackletter (UnifrakturMaguntia)", "UnifrakturMaguntia-Book.ttf"), ("A connected cursive (Dancing Script)", "DancingScript[wght].ttf")]
COLS, ROWS, SHOWN, TILE = 40, 24, 2, 44
MONO, SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BLUE, ORANGE, GREY = (8, 48, 107), (201, 84, 26), (110, 110, 110)


def page(text, face):
    font = ImageFont.truetype(str(ROOT / "data/fonts/latin" / face), 28)
    im = Image.new("L", (COLS * 32, ROWS * 32), 255)
    for i, c in enumerate(text):
        if c.strip():
            cell = Image.new("L", (32, 32), 0)
            d = ImageDraw.Draw(cell)
            l, t, r, b = d.textbbox((0, 0), c, font=font)
            d.text(((32 - (r - l)) / 2 - l, (32 - (b - t)) / 2 - t), c, font=font, fill=255)
            im.paste(Image.eval(cell, lambda v: 255 - v), ((i % COLS) * 32, (i // COLS) * 32))
    return im


def main():
    r = Reader.load(ROOT / "models/reader_en")
    test = e47.text_of("test")
    start = 2 * 512 * 64 + 1
    text = "".join(c if c in r.index and c != "\n" else " " for c in test[start : start + COLS * ROWS])
    mono, label = ImageFont.truetype(MONO, 30), ImageFont.truetype(SANS, 26)
    block = 44 + SHOWN * (TILE + 2 * 38 + 16)
    sheet = Image.new("RGB", (150 + COLS * TILE + 12, len(FACES) * block + 8), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    out = dict(characters=sum(1 for c in text if c.strip()), faces={})
    tmp = HERE / "figures/_decides_input.png"
    for k, (name, face) in enumerate(FACES):
        im = page(text, face)
        im.save(tmp)
        first, after = (r.read_page(tmp, cols=COLS, rounds=n).ljust(len(text)) for n in (0, 3))
        share = lambda a: sum(x == y for x, y in zip(a, text) if y.strip()) / out["characters"]
        out["faces"][name] = dict(file=face, first=share(first), after=share(after), truth=text[: SHOWN * COLS], first_reading=first[: SHOWN * COLS], after_reading=after[: SHOWN * COLS])
        y = 4 + k * block
        d.text((8, y), f"{name}: {100 * share(first):.0f}% of the page read at first sight, {100 * share(after):.1f}% after the page has decided", font=label, fill=(0, 0, 0))
        y += 44
        for row in range(SHOWN):
            sheet.paste(im.crop((0, row * 32, COLS * 32, row * 32 + 32)).resize((COLS * TILE, TILE), Image.LANCZOS).convert("RGB"), (150, y))
            d.text((8, y + 8), "the page", font=label, fill=GREY)
            for line, (tag, got) in enumerate((("first", first), ("after", after))):
                yy = y + TILE + 4 + line * 38
                d.text((8, yy + 2), tag, font=label, fill=GREY)
                for c in range(COLS):
                    i = row * COLS + c
                    if text[i].strip():
                        d.text((150 + c * TILE + 12, yy), got[i], font=mono, fill=BLUE if got[i] == text[i] else ORANGE)
            y += TILE + 2 * 38 + 16
    tmp.unlink()
    sheet.save(HERE / "figures/decides.png")
    (HERE / "figures/decides.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(sheet.size, {k: (round(v["first"], 4), round(v["after"], 4)) for k, v in out["faces"].items()})


if __name__ == "__main__":
    main()
