"""Figure: one passage of MiniMind's text as two learners read it (E64).

The passage is chosen by a fixed rule: the first passage of the test slice (a passage ends at a line
end) with at least 400 characters; its first 400 characters are shown. Behind every token of MiniMind's
tokenizer is a colour: how many bits per character the view mixer needed for it, less how many MiniMind
needed. Blue: the network was surer. Orange: the mixer was surer. Pale: level. The numbers are the frozen
per-token bits of E64 (data/e64/mm_tokens.npz, data/e64/mm_network.npz).
Writes figures/passage.png and figures/passage.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from ilm.reader import FONT, FONT_INDEX  # noqa: E402

SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BLUE, ORANGE, PALE, INK, GREY = np.array([31, 78, 121]), np.array([198, 93, 33]), np.array([244, 244, 242]), (20, 20, 20), (105, 105, 105)
SHOWN, MIN_LEN, CLIP, SIZE, COLS = 400, 400, 6.0, 30, 50


def colour(d):
    """d: mixer bits minus network bits, per character. Positive: the network was surer."""
    t = min(abs(d) / CLIP, 1.0) ** 0.7
    c = PALE + t * ((BLUE if d > 0 else ORANGE) - PALE) * 0.72
    return tuple(int(v) for v in c)


def main():
    text = (ROOT / "data/minimind/test_own.txt").read_text(encoding="utf-8")
    z = np.load(ROOT / "data/e64/mm_tokens.npz")
    off = np.load(ROOT / "data/e64/mm_network.npz")["off"]
    bm, bn, chars = z["learner"], z["network"], z["characters"]
    start = 0
    while True:
        end = text.find("\n", start)
        end = len(text) if end < 0 else end
        if end - start >= MIN_LEN:
            break
        start = end + 1
    a, b = start, start + SHOWN
    toks = [k for k, (x, y) in enumerate(off) if x >= a and y <= b and y > x]
    cjk = ImageFont.truetype(FONT, SIZE, index=FONT_INDEX)
    lab, bold = ImageFont.truetype(SANS, 22), ImageFont.truetype(SANS.replace("Sans.ttf", "Sans-Bold.ttf"), 22)
    cell, line_h, left, top = SIZE + 4, SIZE + 16, 20, 20
    rows = (SHOWN + COLS - 1) // COLS
    W, H = left * 2 + COLS * cell, top + rows * line_h + 150
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    place = lambda i: (left + ((i - a) % COLS) * cell, top + ((i - a) // COLS) * line_h)
    for k in toks:
        x, y = off[k]
        diff = (bm[k] - bn[k]) / max(chars[k], 1)
        for i in range(x, y):
            px, py = place(i)
            d.rectangle([px, py, px + cell - 1, py + line_h - 6], fill=colour(diff))
    for i in range(a, b):
        px, py = place(i)
        ch = text[i]
        if ch.strip():
            w = d.textlength(ch, font=cjk)
            d.text((px + (cell - w) / 2, py + 1), ch, font=cjk, fill=INK)
    y0 = top + rows * line_h + 18
    bar_w = 640
    for i in range(bar_w):
        v = (i / (bar_w - 1) * 2 - 1) * CLIP
        d.line([(left + i, y0), (left + i, y0 + 22)], fill=colour(v))
    d.rectangle([left, y0, left + bar_w - 1, y0 + 22], outline=(190, 190, 190))
    d.text((left, y0 + 30), "the mixer was surer", font=lab, fill=tuple(int(v) for v in ORANGE))
    d.text((left + bar_w / 2 - d.textlength("level", font=lab) / 2, y0 + 30), "level", font=lab, fill=GREY)
    tw = d.textlength("the network was surer", font=lab)
    d.text((left + bar_w - tw, y0 + 30), "the network was surer", font=lab, fill=tuple(int(v) for v in BLUE))
    d.text((left, y0 + 62), f"difference in bits per character, up to {CLIP:g} either way", font=lab, fill=GREY)
    quarters = []
    for q in range(4):
        lo, hi = a + q * SHOWN // 4, a + (q + 1) * SHOWN // 4
        ks = [k for k in toks if lo <= off[k][0] < hi]
        n = sum(chars[k] for k in ks)
        quarters.append(dict(characters=f"{lo - a} to {hi - a - 1}", mixer=float(sum(bm[k] for k in ks) / n), network=float(sum(bn[k] for k in ks) / n)))
    x1 = left + bar_w + 130
    d.text((x1, y0 - 2), "bits per character", font=bold, fill=INK)
    d.text((x1 + 300, y0 - 2), "mixer", font=bold, fill=tuple(int(v) for v in ORANGE))
    d.text((x1 + 410, y0 - 2), "network", font=bold, fill=tuple(int(v) for v in BLUE))
    for r, qd in enumerate(quarters):
        yy = y0 + 26 + r * 24
        d.text((x1, yy), f"characters {qd['characters']}", font=lab, fill=GREY)
        d.text((x1 + 300, yy), f"{qd['mixer']:.2f}", font=lab, fill=INK)
        d.text((x1 + 410, yy), f"{qd['network']:.2f}", font=lab, fill=INK)
    im.save(HERE / "figures/passage.png")
    n = sum(chars[k] for k in toks)
    out = dict(rule="the first passage of the test slice with at least 400 characters; its first 400 characters", passage_starts_at_character=int(a), tokens=len(toks),
               mixer_bits_per_character=float(sum(bm[k] for k in toks) / n), network_bits_per_character=float(sum(bn[k] for k in toks) / n), quarters=quarters,
               share_of_tokens_where_the_mixer_was_surer=float(np.mean([bm[k] < bn[k] for k in toks])))
    (HERE / "figures/passage.json").write_text(json.dumps(out, indent=1) + "\n")
    print(im.size, json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
