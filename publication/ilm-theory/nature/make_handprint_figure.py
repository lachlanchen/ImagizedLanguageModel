"""Figure: handwriting read from print alone (E51). Recomputes the first test page of
E51 (sample number 44; 32,768 characters of held-out text) with the test's own code
and shows a stretch of it: the cells as the reader sees them (handwritten where the
set has the character, print elsewhere), its first reading, and its reading after the
page has decided. Blue: right. Orange: wrong. Grey: print, taken as read.
Writes figures/handprint.png and figures/handprint.json.
"""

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
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e33_one_layer as e33  # noqa: E402
import e51_hand_from_print as e51  # noqa: E402
from ilm import settle  # noqa: E402
from ilm.eye import Eye, by_sign, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402

Z, HAND, K = ROOT / "data/zh_glyph", ROOT / "data/hand", 44
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
COLS, ROWS, START, TILE = 26, 3, 1, 56
BLUE, ORANGE, GREY = (8, 48, 107), (201, 84, 26), (150, 150, 150)


def main():
    torch.set_num_threads(2)
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/result.json").read_text())["design"])
    known = eye.look(canonical)
    printed = canonical.reshape(n, -1).max(1) > 0
    cells, char, sample = np.load(HAND / "cells.npy"), np.load(HAND / "char.npy").astype(np.int64), np.load(HAND / "sample.npy")
    inked = cells.reshape(len(cells), -1).max(1) > 0
    train_stream, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test"))
    short = test[e51.PAGE[0] * e51.CTX : e51.PAGE[1] * e51.CTX + 1]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base, eps = CountBase(mem, n, par), par["eps"]
    idx = np.flatnonzero((sample == K) & inked)
    row_of = -np.ones(n, np.int64)
    row_of[char[idx]] = np.arange(len(idx))
    inst = row_of[short].copy()
    inst[0] = -1
    on = np.unique(inst[inst >= 0])
    sub = -np.ones(len(idx), np.int64)
    sub[on] = np.arange(len(on))
    pinst = np.where(inst >= 0, sub[np.maximum(inst, 0)], -1)
    Wi = e14.windows(pinst)

    def left(hist):
        Wh = e14.windows(hist)
        for j in range(1, e51.CTX + 1):
            m = np.flatnonzero(Wi[:, j] >= 0)
            if len(m):
                yield m * e51.CTX + j, e19.dense_at(base, Wh[m], j)

    right = lambda hist, t, C: settle.right_log_probs(mem, eps, n, hist, t, C)
    q = eye.look(cells[idx][on])
    cand, sim = nearest(q, known, match=eye.match)
    first = e33.read_tokens(base, short, pinst, cand, sim, e51.BETA)
    full = ((e51.BETA / e33.TAU) * by_sign(q, known, n, match=eye.match)).astype(np.float32)
    full[:, ~printed] = -1e4
    after, _ = settle.settle(first, pinst, left, n, full, right, settle.joint_score(mem, eps, n, pinst, full), rounds=e51.ROUNDS)
    shown = pinst[1:] >= 0
    share = lambda h: float((h[1:] == short[1:])[shown].mean())
    font, label = ImageFont.truetype(FONT, 34, index=2), ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    row_h = TILE + 2 * 44 + 18
    sheet = Image.new("RGB", (110 + COLS * TILE + 10, ROWS * row_h + 8), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    span = range(START, START + COLS * ROWS)
    for k, t in enumerate(span):
        r, c = divmod(k, COLS)
        x0, y0 = 110 + c * TILE, 6 + r * row_h
        if c == 0:
            for line, tag in enumerate(("the page", "first", "after")):
                d.text((6, y0 + (14 if line == 0 else TILE + 12 + (line - 1) * 44)), tag, font=label, fill=(110, 110, 110))
        sign = int(short[t])
        if not omega[sign].strip():
            continue
        hand = pinst[t] >= 0
        cell = cells[idx][on][pinst[t]] if hand else canonical[sign]
        sheet.paste(Image.fromarray(255 - cell).resize((TILE - 4, TILE - 4), Image.LANCZOS).convert("RGB"), (x0 + 2, y0))
        for line, got in enumerate((first, after)):
            ch = omega[int(got[t])]
            d.text((x0 + 9, y0 + TILE + 2 + line * 44), ch, font=font, fill=GREY if not hand else (BLUE if got[t] == short[t] else ORANGE))
    sheet.save(HERE / "figures/handprint.png")
    seg = [t for t in span if pinst[t] >= 0]
    out = dict(sample=K, page_characters=int(len(short) - 1), handwritten_tokens=int(shown.sum()), first=share(first), after=share(after),
               shown=dict(cells=len(list(span)), handwritten=len(seg), first_right=int(sum(first[t] == short[t] for t in seg)), after_right=int(sum(after[t] == short[t] for t in seg))))
    (HERE / "figures/handprint.json").write_text(json.dumps(out, indent=1) + "\n")
    print(sheet.size, out)


if __name__ == "__main__":
    main()
