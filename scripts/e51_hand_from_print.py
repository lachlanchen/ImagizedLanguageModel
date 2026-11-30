"""E51 (references/hand_from_print_protocol.md): one-hand handwriting pages read by
the page deciding (E49), from the eye's stored examples and from print alone.

Writes references/evidence/e51_hand_from_print/result.json; saved page by page.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e33_one_layer as e33  # noqa: E402
from ilm import settle  # noqa: E402
from ilm.eye import Eye, by_sign, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402

Z, HAND = ROOT / "data/zh_glyph", ROOT / "data/hand"
EVID = ROOT / "references/evidence/e51_hand_from_print"
CTX, ROUNDS, SAMPLES, BETA, PAGE = e14.CTX, 3, list(range(44, 54)), 4.0, (1024, 1536)


def main():
    torch.set_num_threads(2)
    out, partial = EVID / "result.json", EVID / "partial.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    design = json.loads((ROOT / "references/evidence/e40_eye_pose/result.json").read_text())["design"]
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    eye = Eye(**design)
    known = eye.look(canonical)
    printed = canonical.reshape(n, -1).max(1) > 0
    z = np.load(ROOT / "models/eye_memory_zh/memory.npz")
    oidx = {c: i for i, c in enumerate(omega)}
    memory = torch.cat([known, torch.from_numpy(np.concatenate([z["shape"], z["pose"]], 1).astype(np.float32))])
    labels = np.concatenate([np.arange(n), np.array([oidx[chr(int(c))] for c in z["codepoint"]])])
    cells, char, sample = np.load(HAND / "cells.npy"), np.load(HAND / "char.npy").astype(np.int64), np.load(HAND / "sample.npy")
    inked = cells.reshape(len(cells), -1).max(1) > 0
    train_stream, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test"))
    short = test[PAGE[0] * CTX : PAGE[1] * CTX + 1]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base, eps = CountBase(mem, n, par), par["eps"]
    right = lambda hist, t, C: settle.right_log_probs(mem, eps, n, hist, t, C)
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/hand_from_print_protocol.md", design=design, shape_weight=BETA, windows=list(PAGE), pages={})
    for k in SAMPLES:
        if str(k) in res["pages"]:
            continue
        t0 = time.time()
        idx = np.flatnonzero((sample == k) & inked)
        row_of = -np.ones(n, np.int64)
        row_of[char[idx]] = np.arange(len(idx))
        inst = row_of[short].copy()
        inst[0] = -1
        shown = inst[1:] >= 0
        on = np.unique(inst[inst >= 0])
        sub = -np.ones(len(idx), np.int64)
        sub[on] = np.arange(len(on))
        pinst = np.where(inst >= 0, sub[np.maximum(inst, 0)], -1)
        truth = char[idx][on]
        acc = lambda h: float((h[1:] == short[1:])[shown].mean())
        Wi = e14.windows(pinst)

        def left(hist):
            Wh = e14.windows(hist)
            for j in range(1, CTX + 1):
                m = np.flatnonzero(Wi[:, j] >= 0)
                if len(m):
                    yield m * CTX + j, e19.dense_at(base, Wh[m], j)

        q = eye.look(cells[idx][on])
        page = dict(characters_in_sample=int(len(idx)), forms_on_page=int(len(on)), share_of_tokens_handwritten=float(shown.mean()))
        for name, protos, lab in (("stored_examples", memory, labels), ("print_alone", known, None)):
            cand, sim = nearest(q, protos, labels=lab, match=eye.match)
            first = e33.read_tokens(base, short, pinst, cand, sim, BETA)
            shape = (BETA / e33.TAU) * sim.astype(np.float64)
            h = first
            for _ in range(ROUNDS):
                h, _ = settle.sweep(h, pinst, left, n, cand=cand, shape=shape)
            full = ((BETA / e33.TAU) * by_sign(q, protos, n, labels=lab, match=eye.match)).astype(np.float32)
            full[:, ~printed] = -1e4
            hf, done = settle.settle(first, pinst, left, n, full, right, settle.joint_score(mem, eps, n, pinst, full), rounds=ROUNDS)
            page[name] = dict(forms_named_by_the_eye=float((cand[:, 0] == truth).mean()), forms_with_truth_among_16=float((cand == truth[:, None]).any(1).mean()),
                              first=acc(first), e45=acc(h), page_decides=acc(hf), rounds=done)
        page["seconds"] = round(time.time() - t0)
        res["pages"][str(k)] = page
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(k, json.dumps({a: {b: (round(v, 4) if isinstance(v, float) else v) for b, v in page[a].items() if b in ("first", "e45", "page_decides")} for a in ("stored_examples", "print_alone")}), page["seconds"], flush=True)
    P = res["pages"]
    col = lambda reader, key: np.array([v[reader][key] for v in P.values()])
    S = {reader: {key: float(np.median(col(reader, key))) for key in ("first", "e45", "page_decides")} for reader in ("stored_examples", "print_alone")}
    S["print_alone"]["lowest_page"] = float(col("print_alone", "page_decides").min())
    S["print_alone"]["highest_page_by_e45"] = float(col("print_alone", "e45").max())
    S["stored_examples"]["pages_better_than_e45"] = int((col("stored_examples", "page_decides") > col("stored_examples", "e45")).sum())
    S["pages_below_first"] = int(sum((col(r, "page_decides") < col(r, "first")).sum() for r in ("stored_examples", "print_alone")))
    res["summary"] = S
    res["predictions"] = dict(stored_examples=bool(S["stored_examples"]["page_decides"] >= 0.97 and S["stored_examples"]["pages_better_than_e45"] == len(P)),
                              print_alone=bool(S["print_alone"]["page_decides"] >= 0.88 and S["print_alone"]["lowest_page"] >= 0.75),
                              e45_from_print_below_half=bool(S["print_alone"]["highest_page_by_e45"] < 0.50), no_page_below_first=bool(S["pages_below_first"] == 0))
    res["decisions"] = dict(reads_a_hand_from_print_alone=res["predictions"]["print_alone"])
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=S, predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
