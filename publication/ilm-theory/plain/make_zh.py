"""Render every character named as \\zh{HEX} in reading_by_looking.tex to figures/zh/HEX.png
(the TeX installation has no Chinese font, so characters are set as small images)."""

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def main():
    font = ImageFont.truetype(FONT, 120, index=2)
    (HERE / "figures/zh").mkdir(parents=True, exist_ok=True)
    for code in sorted(set(re.findall(r"\\zh\{([0-9A-Fa-f]{4,5})\}", (HERE / "reading_by_looking.tex").read_text()))):
        im = Image.new("L", (140, 140), 255)
        d = ImageDraw.Draw(im)
        c = chr(int(code, 16))
        l, t, r, b = d.textbbox((0, 0), c, font=font)
        d.text(((140 - (r - l)) / 2 - l, (140 - (b - t)) / 2 - t), c, font=font, fill=0)
        im.save(HERE / f"figures/zh/{code.upper()}.png")


if __name__ == "__main__":
    main()
