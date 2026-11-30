"""E46 (references/eye_one_hand_protocol.md): getting used to one person's
handwriting. Each page is written in one sample number of the handwriting set, so a
character's image repeats wherever the character does; the reader reads it from
stored means and then settles every form by the E45 rule.

Writes references/evidence/e46_eye_one_hand/result.json; saved page by page.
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
import e12e_canonicalise as canon  # noqa: E402
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e33_one_layer as e33  # noqa: E402
import e45_eye_page_rate as e45  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z, HAND = ROOT / "data/zh_glyph", ROOT / "data/hand"
EVID, E40 = ROOT / "references/evidence/e46_eye_one_hand", ROOT / "references/evidence/e40_eye_pose"
WINDOWS, CTX, ROUNDS, SAMPLES, DEV_SAMPLE = 512, e14.CTX, 3, list(range(44, 54)), 40


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    e40 = json.loads((E40 / "result.json").read_text())
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    eye = Eye(**e40["design"])
    known = eye.look(canonical)
    z = np.load(ROOT / "models/eye_memory_zh/memory.npz")  # the stored means of the training samples and the historic stages
    oidx = {c: i for i, c in enumerate(omega)}
    mlab = np.array([oidx[chr(int(c))] for c in z["codepoint"]])
    memory = torch.cat([known, torch.from_numpy(np.concatenate([z["shape"], z["pose"]], 1).astype(np.float32))])
    labels = np.concatenate([np.arange(n), mlab])
    cells, char, sample = np.load(HAND / "cells.npy"), np.load(HAND / "char.npy").astype(np.int64), np.load(HAND / "sample.npy")
    inked = cells.reshape(len(cells), -1).max(1) > 0
    train_stream, test, dev_full = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    short, dev = test[: WINDOWS * CTX + 1], dev_full[: e33.DEV_WINDOWS * CTX + 1]
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)

    def page(k, stream):
        """The images of sample number k, the candidates of each, and for every token of the stream its image or -1."""
        idx = np.flatnonzero((sample == k) & inked)
        row_of = -np.ones(n, np.int64)
        row_of[char[idx]] = np.arange(len(idx))
        inst = row_of[stream].copy()
        inst[0] = -1
        cand, sim = nearest(eye.look(cells[idx]), memory, labels=labels, match=eye.match)
        return char[idx], inst, cand, sim

    def scored(h, inst):
        bits = e14.apply(canon.features(mem, h, short), par, n)
        m = len(bits)
        shown = inst[1:] >= 0
        return dict(tokens_recognised=float((h[1:] == short[1:])[shown].mean()), bits=float(bits.mean()), minus_canonical=boot(bits - modern[:m], art[:m], np.ones(m, bool)))

    _, dinst, dcand, dsim = page(DEV_SAMPLE, dev)
    dshown = dinst[1:] >= 0
    best = None
    for b in e19.BETAS:  # one weight for all pages, from the development page in sample number 40
        h = e33.read_tokens(base, dev, dinst, dcand, dsim, b)
        acc = float((h[1:] == dev[1:])[dshown].mean())
        best = (acc, b) if best is None or acc > best[0] else best
    beta = best[1]
    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/eye_one_hand_protocol.md", design=e40["design"], rounds=ROUNDS, context_windows=WINDOWS,
                                                                         beta=beta, development_tokens_recognised=best[0], pages={})
    for k in SAMPLES:
        if str(k) in res["pages"]:
            continue
        t0 = time.time()
        truth, inst, cand, sim = page(k, short)
        shape = (beta / e33.TAU) * sim.astype(np.float64)
        chain = [e33.read_tokens(base, short, inst, cand, sim, beta)]
        for _ in range(ROUNDS):
            chain.append(e45.sweep(base, short, inst, cand, shape, chain[-1], n)[1])
        res["pages"][str(k)] = dict(characters=int(len(truth)), share_of_tokens_handwritten=float((inst[1:] >= 0).mean()), images_named_alone=float((cand[:, 0] == truth).mean()),
                                    first=scored(chain[0], inst), settled=scored(chain[-1], inst), seconds=round(time.time() - t0))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        r = res["pages"][str(k)]
        print(k, json.dumps(dict(characters=r["characters"], alone=round(r["images_named_alone"], 4), first=round(r["first"]["tokens_recognised"], 4), settled=round(r["settled"]["tokens_recognised"], 4),
                                 above_first=round(r["first"]["minus_canonical"]["mean"], 3), above_settled=round(r["settled"]["minus_canonical"]["mean"], 3))), flush=True)
    P = res["pages"]
    a = np.array([v["first"]["tokens_recognised"] for v in P.values()])
    b = np.array([v["settled"]["tokens_recognised"] for v in P.values()])
    above = np.array([v["settled"]["minus_canonical"]["mean"] for v in P.values()])
    res["summary"] = dict(pages=len(P), median_tokens=dict(first=float(np.median(a)), settled=float(np.median(b))), median_gain=float(np.median(b - a)), smallest_change=float((b - a).min()),
                          median_bits_above=dict(first=float(np.median([v["first"]["minus_canonical"]["mean"] for v in P.values()])), settled=float(np.median(above))), pages_within_half_a_bit=int((above <= 0.5).sum()))
    res["predictions"] = dict(no_page_worse_by_half_a_point=bool((b >= a - 0.005).all()), median_gain_two_points=bool(np.median(b - a) >= 0.02), median_within_half_a_bit=bool(np.median(above) <= 0.50))
    res["decisions"] = dict(reader_gets_used_to_a_hand=bool(res["predictions"]["no_page_worse_by_half_a_point"] and res["predictions"]["median_gain_two_points"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=res["summary"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
