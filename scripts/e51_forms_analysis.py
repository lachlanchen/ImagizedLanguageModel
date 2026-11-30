"""Analysis after E51 (not registered; no decision rests on it): how often must a
form occur on a page before the reader knows it? Recomputes the first test page of
E51 (sample number 44) read from print alone, and records for every handwritten form
its number of occurrences, whether the eye had the right sign among its sixteen
choices, and whether the page deciding read it rightly.

Writes references/evidence/e51_hand_from_print/forms_analysis.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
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
BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 64), (65, 10 ** 9)]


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
    truth = char[idx][on]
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
    hf, _ = settle.settle(first, pinst, left, n, full, right, settle.joint_score(mem, eps, n, pinst, full), rounds=e51.ROUNDS)
    t = np.flatnonzero(pinst >= 0)
    occ = np.bincount(pinst[t], minlength=len(on))
    sign_first, sign_after = np.zeros(len(on), np.int64), np.zeros(len(on), np.int64)
    sign_after[pinst[t]] = hf[t]
    first_right = np.zeros(len(on))
    np.add.at(first_right, pinst[t], first[t] == short[t])
    ok, among = sign_after == truth, (cand == truth[:, None]).any(1)
    rows = []
    for lo, hi in BINS:
        m = (occ >= lo) & (occ <= hi)
        if m.any():
            rows.append(dict(occurrences=[lo, min(hi, int(occ.max()))], forms=int(m.sum()), tokens=int(occ[m].sum()), share_of_forms_read=float(ok[m].mean()),
                             share_of_tokens_read_at_first=float(first_right[m].sum() / occ[m].sum()), share_with_truth_among_the_eyes_16=float(among[m].mean()),
                             share_read_where_truth_was_not_among_16=float(ok[m & ~among].mean()) if (m & ~among).any() else None))
    out = dict(note="analysis after E51, not registered", sample=K, forms=int(len(on)), tokens=int(len(t)), share_of_tokens_read=float((hf[t] == short[t]).mean()), by_occurrences=rows)
    (e51.EVID / "forms_analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
