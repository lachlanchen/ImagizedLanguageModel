"""E48 (references/page_slant_protocol.md): the page's own slant. One number per
page, measured from the ink with no label, is taken out of every cell before the
eye of E40 looks. Each face is read twice: as before, and with the slant removed.

  python3 scripts/e48_page_slant.py latin     the 17 Latin faces of E47
  python3 scripts/e48_page_slant.py chinese   the 11 fresh Chinese faces of E43/E45
  python3 scripts/e48_page_slant.py           both, then the result

Writes references/evidence/e48_page_slant/result.json; saved face by face.
"""

import json
import math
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
import e45_eye_page_rate as e45  # noqa: E402
import e47_english as e47  # noqa: E402
from ilm.eye import Eye, deslant, nearest, slant, slant_moments  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402

EVID = ROOT / "references/evidence/e48_page_slant"
WINDOWS, CTX, ROUNDS = 512, e14.CTX, 3


def read_face(eye, known, base, n, cells, ids, short, dpage, reference):
    """Both readings of one face. cells: (len(ids), 32, 32), the face's cell of each character in ids."""
    row_of = -np.ones(n, np.int64)
    row_of[ids] = np.arange(len(ids))
    inst, dinst = row_of[short].copy(), row_of[dpage].copy()
    inst[0] = dinst[0] = -1
    shown, dshown = inst[1:] >= 0, dinst[1:] >= 0
    mom = slant_moments(cells)
    count = lambda page: np.bincount(page[1:][page[1:] >= 0], minlength=len(ids)).astype(np.float64)
    measured = dict(page=slant(mom, count(inst)) - reference, development=slant(mom, count(dinst)) - reference)
    out = dict(characters=int(len(ids)), slant=measured)
    for arm, t_page, t_dev in (("as_before", 0.0, 0.0), ("slant_removed", measured["page"], measured["development"])):
        cand, sim = nearest(eye.look(deslant(cells, t_page)), known, match=eye.match)
        dcand, dsim = (cand, sim) if t_dev == t_page else nearest(eye.look(deslant(cells, t_dev)), known, match=eye.match)
        best = None
        for b in e19.BETAS:
            h = e33.read_tokens(base, dpage, dinst, dcand, dsim, b)
            acc = float((h[1:] == dpage[1:])[dshown].mean())
            best = (acc, b) if best is None or acc > best[0] else best
        shape = (best[1] / e33.TAU) * sim.astype(np.float64)
        chain = [e33.read_tokens(base, short, inst, cand, sim, best[1])]
        for _ in range(ROUNDS):
            chain.append(e45.sweep(base, short, inst, cand, shape, chain[-1], n)[1])
        w = count(inst)
        out[arm] = dict(beta=best[1], eye_alone=float(w[cand[:, 0] == ids].sum() / w.sum()), first=float((chain[0][1:] == short[1:])[shown].mean()), settled=float((chain[-1][1:] == short[1:])[shown].mean()))
    return out


def latin(res, save):
    from fontTools.ttLib import TTFont

    from ilm.reader import Reader, vocabulary

    train, dev, test = (e47.text_of(k) for k in ("train", "validation", "test"))
    vocab = vocabulary(train)
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda t: np.array([index.get(c, 0) for c in t], np.int64)
    tr, dv, te = enc(train), enc(dev), enc(test)
    n = len(vocab)
    kept = ROOT / "data/e48/reader_en"
    if (kept / "params.json").exists():
        reader = Reader.load(kept)
    else:
        reader = Reader.build(tr, vocab, dv, log=lambda *_: None)
        reader.save(kept)
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
    canonical = reader.cells()
    known = eye.look(canonical)
    inked = canonical.reshape(n, -1).max(1) > 0
    reference = slant(slant_moments(canonical), np.bincount(tr, minlength=n) * inked)
    res["latin_reference_slant"] = reference
    base = CountBase(reader.mem, n, reader.par)
    short, dpage = te[: WINDOWS * CTX + 1], dv[: e47.DEV_WINDOWS * CTX + 1]
    for name, path in e47.FACES.items():
        if name in res["latin"] or not Path(path).exists():
            continue
        t0 = time.time()
        cells, has = e47.cells_in(path, vocab)
        ids = np.flatnonzero(has)
        r = read_face(eye, known, base, n, cells[ids], ids, short, dpage, reference)
        r["stated_slant"] = math.tan(math.radians(float(TTFont(path, lazy=True)["post"].italicAngle)))
        r["seconds"] = round(time.time() - t0)
        res["latin"][name] = r
        save()
        print(name, json.dumps(dict(stated=round(r["stated_slant"], 4), measured=round(r["slant"]["page"], 4), before=round(r["as_before"]["settled"], 4), after=round(r["slant_removed"]["settled"], 4))), flush=True)


def chinese(res, save):
    import e43_eye_selfcheck as e43
    from ilm.visual_lm.ptlm_memory import RunMemory

    Z = ROOT / "data/zh_glyph"
    fresh = json.loads((ROOT / "references/evidence/e43_eye_selfcheck/fresh_faces.json").read_text())["faces"]
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/result.json").read_text())["design"])
    known = eye.look(canonical)
    train_stream, test, dev_full = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    inked = canonical.reshape(n, -1).max(1) > 0
    reference = slant(slant_moments(canonical), np.bincount(train_stream, minlength=n) * inked)
    res["chinese_reference_slant"] = reference
    short, dpage = test[: WINDOWS * CTX + 1], dev_full[: e33.DEV_WINDOWS * CTX + 1]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    base = CountBase(RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=()), n, par)
    cells, has = e43.render_fresh(omega, canonical, fresh)
    for name in fresh:
        if name in res["chinese"]:
            continue
        t0 = time.time()
        ids = np.flatnonzero(has[name])
        r = read_face(eye, known, base, n, cells[name][ids], ids, short, dpage, reference)
        r["seconds"] = round(time.time() - t0)
        res["chinese"][name] = r
        save()
        print(name, json.dumps(dict(measured=round(r["slant"]["page"], 4), before=round(r["as_before"]["settled"], 4), after=round(r["slant_removed"]["settled"], 4))), flush=True)


def main():
    torch.set_num_threads(2)
    out, partial = EVID / "result.json", EVID / "partial.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/page_slant_protocol.md", latin={}, chinese={})
    save = lambda: partial.write_text(json.dumps(res, indent=1) + "\n")
    part = sys.argv[1] if len(sys.argv) > 1 else "both"
    if part in ("latin", "both"):
        latin(res, save)
    if part in ("chinese", "both"):
        chinese(res, save)
    L, C = res["latin"], res["chinese"]
    if len(L) < sum(Path(p).exists() for p in e47.FACES.values()) or len(C) < 11:
        return
    italic, upright = [k for k in L if k in e47.ITALIC], [k for k in L if k not in e47.ITALIC]
    med = lambda rows, arm: float(np.median([r[arm]["settled"] for r in rows]))
    res["summary"] = dict(largest_slant_error=float(max(abs(v["slant"]["page"] - v["stated_slant"]) for v in L.values())),
                          italic={k: dict(before=L[k]["as_before"]["settled"], after=L[k]["slant_removed"]["settled"]) for k in italic},
                          italic_median=dict(before=med([L[k] for k in italic], "as_before"), after=med([L[k] for k in italic], "slant_removed")),
                          upright_median=dict(before=med([L[k] for k in upright], "as_before"), after=med([L[k] for k in upright], "slant_removed")),
                          chinese_median=dict(before=med(C.values(), "as_before"), after=med(C.values(), "slant_removed")))
    S = res["summary"]
    res["predictions"] = dict(measurement_within_0p05=bool(S["largest_slant_error"] <= 0.05),
                              italics_all_better_and_median_95=bool(all(v["after"] > v["before"] for v in S["italic"].values()) and S["italic_median"]["after"] >= 0.95),
                              latin_modern_italic_below_95=bool(S["italic"]["Latin Modern Roman Italic"]["after"] < 0.95),
                              no_harm=bool(abs(S["upright_median"]["after"] - S["upright_median"]["before"]) < 0.003 and abs(S["chinese_median"]["after"] - S["chinese_median"]["before"]) < 0.003))
    res["decisions"] = dict(the_eye_takes_the_slant_out=bool(res["predictions"]["italics_all_better_and_median_95"] and res["predictions"]["no_harm"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=S, predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
