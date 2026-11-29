"""E12e (references/ilm_first_principles_protocol.md): canonicalise, then count.

A nearest-shape recogniser (raw-pixel cosine against the training-face cells)
maps every serif cell to a character; the frozen E14 count system reads the
recognised history and is scored on the true next character.
Writes references/evidence/e12_zh/canonicalise.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from e12_forms_and_structure import SERIF, render, serif_index  # noqa: E402
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402

EVID = ROOT / "references/evidence/e12_zh"
CTX = e14.CTX


def recognise(serif, face):
    """Index of the nearest training-face cell (cosine on raw pixels) for every serif cell."""
    A = serif.reshape(len(serif), -1).astype(np.float32)
    B = face.reshape(len(face), -1).astype(np.float32)
    A /= np.linalg.norm(A, axis=1, keepdims=True).clip(1e-6)
    B /= np.linalg.norm(B, axis=1, keepdims=True).clip(1e-6)
    out = np.zeros(len(A), np.int64)
    for s in range(0, len(A), 2048):
        out[s : s + 2048] = (A[s : s + 2048] @ B.T).argmax(1)
    return out


def features(mem, hist, true):
    """E14 features with the history taken from `hist` and the targets from `true`."""
    Wh, Wy = e14.windows(hist), e14.windows(true)
    n = len(Wh)
    S = Wh + 2
    kn = np.zeros((n, CTX))
    cache = {r: np.zeros((n, CTX)) for r in e14.RHOS}
    ind, klen = np.zeros((n, CTX)), np.zeros((n, CTX), np.int8)
    for j in range(1, CTX + 1):
        y = Wy[:, j : j + 1]
        cols = [S[:, j - k] if j - k >= 0 else np.full(n, BOS) for k in (3, 2, 1)]
        kn[:, j - 1] = mem.prob(np.stack(cols, 1), Wy[:, j] + 2)
        eq = Wh[:, :j] == y
        dist = (j - 1 - np.arange(j)).astype(np.float64)
        for r in e14.RHOS:
            wts = r ** dist
            cache[r][:, j - 1] = (eq * wts).sum(1) / wts.sum()
        if j < 2:
            continue
        m1 = Wh[:, 0 : j - 1] == Wh[:, j - 1 : j]
        hit = Wh[:, 1:j] == y
        n1 = m1.sum(1)
        p, k = np.where(n1 > 0, (m1 & hit).sum(1) / np.maximum(n1, 1), 0.0), (n1 > 0).astype(np.int8)
        if j >= 3:
            m2 = m1[:, 1:] & (Wh[:, 0 : j - 2] == Wh[:, j - 2 : j - 1])
            n2 = m2.sum(1)
            has = n2 > 0
            p = np.where(has, (m2 & hit[:, 1:]).sum(1) / np.maximum(n2, 1), p)
            k = np.where(has, 2, k)
            if j >= 4:
                m3 = m2[:, 1:] & (Wh[:, 0 : j - 3] == Wh[:, j - 3 : j - 2])
                n3 = m3.sum(1)
                has = n3 > 0
                p = np.where(has, (m3 & hit[:, 2:]).sum(1) / np.maximum(n3, 1), p)
                k = np.where(has, 3, k)
        ind[:, j - 1], klen[:, j - 1] = p, k
    return dict(kn=kn, cache=cache, ind=ind, klen=klen)


def main():
    D = e14.DIRS["zh"]
    out = EVID / "canonicalise.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    train, test = np.load(D / "train.npy"), np.load(D / "test.npy").astype(np.int64)
    counts, face = np.load(D / "counts.npy"), np.load(D / "glyphs.npy")
    omega = json.loads((D / "omega.json").read_text())["omega"]
    art = np.load(D / "test_article.npy")[1:]
    serif = render(omega, ImageFont.truetype(str(SERIF), 28, index=serif_index()))
    rec = recognise(serif, face)
    correct = rec == np.arange(len(omega))
    recognised = rec[test]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}  # JSON keys are strings
    mem = RunMemory.build([train.astype(np.int64) + 2], len(omega) + 2).modified_kn(prune_orders=())
    bits_serif = e14.apply(features(mem, recognised, test), par, len(omega))
    bits_face = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    y = test[1:][: len(bits_serif)]
    cnt = counts[y]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    seen = counts > 0
    forms = json.loads((EVID / "forms_structure.json").read_text())["forms"]["G"]
    res = dict(
        protocol="references/ilm_first_principles_protocol.md (E12e)",
        recognition=dict(types_all=float(correct.mean()), types_seen=float(correct[seen].mean()),
                         test_tokens=float(correct[test[:-1]].mean()), n_types=int(len(omega))),
        count_system=dict(serif_through_recogniser={k: float(bits_serif[m].mean()) for k, m in masks.items() if m.any()},
                          training_face={k: float(bits_face[: len(y)][m].mean()) for k, m in masks.items() if m.any()},
                          serif_minus_face={k: boot(bits_serif - bits_face[: len(y)], art[: len(y)], m) for k, m in masks.items()}),
        glyph_transformer=dict(serif=forms["serif"]["all"], training_face=forms["training_face_all"]),
    )
    res["nearest_shape_is_enough"] = bool(res["count_system"]["serif_minus_face"]["all"]["mean"] < 0.5)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
