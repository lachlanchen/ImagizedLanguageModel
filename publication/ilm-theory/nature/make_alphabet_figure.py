"""Figure: the alphabet and the words the learner of E59 found, given lines of print as
images and no character code. The serif face of the test is read again by the test's
own code (the forms and the cuts must come out as registered, or the script stops).
Top: its 96 most frequent forms, each shown by its first piece of ink, most frequent
first; a form the learner cut into two forms it knew is shown with the cut. Bottom:
its 24 most frequent words of two or more signs, drawn from its own forms. The small
grey characters are what a person would call each form; the learner was never given
them. Writes figures/alphabet.png and figures/alphabet.json.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
import e59_pixels_only_learner as e59  # noqa: E402
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402

SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GREY, ORANGE, S = (120, 120, 120), (201, 84, 26), 3
COLS, ROWS, TW, TH = 24, 4, 64, 132


def main():
    torch.set_num_threads(2)
    res = json.loads((ROOT / "references/evidence/e59_pixels_only_learner/result.json").read_text())
    name, file, _ = e59.FACES[0]
    reg = res["faces"][name]
    font = ImageFont.truetype(str(e59.FONTS / file), e59.SIZE)
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
    tr = e59.wrap(e47.text_of("train")[: e59.N_TRAIN].replace("\n", " "))
    C, RAW, G, L = e59.gather(tr, font, True)
    form, R, first = e59.cluster(eye, C)
    K = len(R)
    size = np.bincount(form, minlength=K)
    parts = e59.cut_touching(eye, R, first, RAW, size)
    if (len(form), K, len(parts)) != (reg["pieces"], reg["forms"], reg["forms_cut_in_two"]):
        raise SystemExit(f"read {len(form)} pieces, {K} forms, {len(parts)} cut; registered {reg['pieces']}, {reg['forms']}, {reg['forms_cut_in_two']}")
    by = collections.defaultdict(collections.Counter)
    for f, lab in zip(form, L):
        by[int(f)][lab] += 1
    major = {f: c.most_common(1)[0][0] for f, c in by.items()}
    strip = {f: RAW[first[f]] for f in range(K)}
    spell = lambda f: (spell(parts[f][0]) + spell(parts[f][1])) if f in parts else (f,)
    gap = lines.space_gap_mixture(G[G >= 0], cap=97)
    words, cur = collections.Counter(), []
    for f, g in zip(form, G):
        if (g < 0 or g > gap) and cur:
            words[tuple(cur)] += 1
            cur = []
        cur.extend(spell(int(f)))
    top = np.argsort(-size, kind="stable")[: COLS * ROWS]
    small, label, bold = ImageFont.truetype(SANS, 15), ImageFont.truetype(SANS, 20), ImageFont.truetype(SANS.replace("Sans.ttf", "Sans-Bold.ttf"), 22)
    wtop = [w for w, _ in words.most_common(400) if len(w) >= 2][:24]
    W = COLS * TW + 20
    sheet = Image.new("RGB", (W, 44 + ROWS * TH + 56 + 3 * 150 + 10), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), f"The {COLS * ROWS} most frequent of the {K} forms the learner found in {len(form):,} pieces of ink (it was given no letters)", font=bold, fill=(0, 0, 0))

    def paste(im, x, y, box_w):
        im = Image.fromarray(255 - im).resize((im.shape[1] * S, im.shape[0] * S), Image.LANCZOS)
        if im.size[0] > box_w:
            im = im.resize((box_w, im.size[1]), Image.LANCZOS)
        sheet.paste(im.convert("RGB"), (x + (box_w - im.size[0]) // 2, y))
        return x + (box_w - im.size[0]) // 2, im.size[0]

    for k, f in enumerate(top):
        f = int(f)
        r, c = divmod(k, COLS)
        x, y = 10 + c * TW, 44 + r * TH
        x0, w = paste(strip[f], x, y, TW - 4)
        if f in parts:  # shown with the cut the learner made: the widths of the two forms it is
            a, b = strip[parts[f][0]].shape[1], strip[parts[f][1]].shape[1]
            cx = x0 + int(round(w * a / (a + b)))
            d.line([cx, y + 6, cx, y + 32 * S - 6], fill=ORANGE, width=2)
        d.text((x + 4, y + 32 * S + 2), f"{size[f]:,}", font=small, fill=GREY)
        d.text((x + 4, y + 32 * S + 18), major[f] if major[f] else "·", font=small, fill=GREY)
    y0 = 44 + ROWS * TH + 8
    d.text((10, y0), "Its most frequent words of two or more signs, drawn from its own forms", font=bold, fill=(0, 0, 0))
    for k, w in enumerate(wtop):
        r, c = divmod(k, 8)
        x, y = 10 + c * (W - 20) // 8, y0 + 40 + r * 150
        for f in w:
            im = Image.fromarray(255 - strip[f]).resize((strip[f].shape[1] * 2, 64), Image.LANCZOS)
            sheet.paste(im.convert("RGB"), (x, y))
            x += im.size[0] + 2
        d.text((10 + c * (W - 20) // 8, y + 68), f"{words[w]:,}", font=small, fill=GREY)
    sheet.save(HERE / "figures/alphabet.png")
    out = dict(face=name, pieces=int(len(form)), forms=K, cut_in_two=len(parts), shown=int(len(top)), shown_share_of_pieces=float(size[top].sum() / len(form)),
               shown_cut=int(sum(int(f) in parts for f in top)), shown_labels=[major[int(f)] for f in top], words=[["".join(major[f] for f in w), int(words[w])] for w in wtop], distinct_words=len(words))
    (HERE / "figures/alphabet.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(sheet.size, {k: v for k, v in out.items() if k not in ("shown_labels", "words")})


if __name__ == "__main__":
    main()
