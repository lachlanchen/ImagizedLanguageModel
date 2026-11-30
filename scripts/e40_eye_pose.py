"""E40 (references/eye_pose_protocol.md): the eye keeps where the mark was. The E39
description gets six pose numbers (where the ink sits, how large it is) and,
optionally, strokes thinned to one pixel. Both are chosen on development faces by
tokens read; the confirmatory test is 47 faces that nothing has been scored on.

Stages kept on disk: design; fresh faces one by one; the E39 forms again (secondary).
Writes references/evidence/e40_eye_pose/{design.json, result.json}.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e12e_canonicalise as canon  # noqa: E402
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e30_font_independent_layer as e30  # noqa: E402
import e33_one_layer as e33  # noqa: E402
import e35_font_coverage as e35  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e40_eye_pose"
KAPPAS, WINDOWS, CTX = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0], 512, e14.CTX
E39 = json.loads((ROOT / "references/evidence/e39_reading_eye/design.json").read_text())["chosen"]


def choose_design(cells, has, canonical, dev):
    """kappa and thinning by the share of development-text tokens read from canonical
    prototypes alone, averaged over the development faces. The first setting tried is the E39 eye."""
    kept = EVID / "design.json"
    if kept.exists():
        return json.loads(kept.read_text())
    faces = [n for n, v in e30.FACES.items() if v[2] == "train" and n != "Noto Sans Regular"]
    tok = np.bincount(dev[1:], minlength=len(canonical)).astype(np.float64)
    types = np.flatnonzero(tok > 0)
    table = []
    for thin in (False, True):
        eye = Eye(**E39, thin=thin)
        known = eye.look(canonical)
        acc = {k: {} for k in KAPPAS}
        for f in faces:
            ids = types[has[f][types]]
            seen = eye.look(cells[f][ids])
            S0 = seen[:, :-6] @ known[:, :-6].T
            D = (seen[:, -6:] ** 2).sum(1, keepdim=True) + (known[:, -6:] ** 2).sum(1)[None] - 2 * seen[:, -6:] @ known[:, -6:].T
            for k in KAPPAS:
                right = (S0 - k * D).argmax(1).numpy() == ids
                acc[k][f] = float(tok[ids][right].sum() / tok[ids].sum())
        for k in KAPPAS:
            table.append(dict(thin=thin, pose_weight=k, mean=float(np.mean(list(acc[k].values()))), faces=acc[k]))
            print(json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in table[-1].items() if a != "faces"}), flush=True)
    best = max(table, key=lambda r: r["mean"])  # the first of equal settings, so no change unless a change reads more
    design = dict(chosen=dict(E39, pose_weight=best["pose_weight"], thin=best["thin"]), e39_eye_development_tokens=table[0]["mean"], development_tokens=best["mean"],
                  development_by_face=best["faces"], e39_eye_by_face=table[0]["faces"], development_faces=faces, table=table)
    kept.write_text(json.dumps(design, indent=1) + "\n")
    return design


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    cells, has = e30.render_faces(omega, canonical)
    train_stream, test, dev_full = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    design = choose_design(cells, has, canonical, dev_full)
    print(json.dumps(dict(chosen=design["chosen"], development_tokens=design["development_tokens"], e39_eye=design["e39_eye_development_tokens"])), flush=True)
    eye1, eye2 = Eye(**E39), Eye(**design["chosen"])
    known1, known2 = eye1.describe(canonical), eye2.look(canonical)
    raw_known = F.normalize(torch.from_numpy(canonical).float().flatten(1), dim=-1)
    dev = dev_full[: e33.DEV_WINDOWS * CTX + 1]
    short = test[: WINDOWS * CTX + 1]
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    tok = np.bincount(test[1:], minlength=n).astype(np.float64)

    def bits_above(h, truth):
        bits = e14.apply(canon.features(mem, h, truth), par, n)
        m = len(bits)
        return dict(bits=float(bits.mean()), minus_canonical=boot(bits - modern[:m], art[:m], np.ones(m, bool)))

    def with_context(truth, inst, cand, sim, dinst, dcand, dsim):
        """beta on the development page, then the page read with context; shares are of the tokens shown in the form."""
        dshown = dinst[1:] >= 0
        best = None
        for beta in e19.BETAS:
            h = e33.read_tokens(base, dev, dinst, dcand, dsim, beta)
            acc = float((h[1:] == dev[1:])[dshown].mean()) if dshown.any() else 0.0
            best = (acc, beta) if best is None or acc > best[0] else best
        h = e33.read_tokens(base, truth, inst, cand, sim, best[1])
        shown = inst[1:] >= 0
        return dict(beta=best[1], tokens_recognised=float((h[1:] == truth[1:])[shown].mean()), **bits_above(h, truth))

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/eye_pose_protocol.md", design=design["chosen"], e39_design=E39,
                                                                         context_windows=WINDOWS, faces={}, e39_forms={})
    more_cells, more_has = e35.render_more(omega, canonical)
    for name in more_cells:  # the 47 faces nothing has been scored on
        if name in res["faces"]:
            continue
        t0 = time.time()
        ids = np.flatnonzero(more_has[name])
        imgs = more_cells[name][ids]
        row_of = -np.ones(n, np.int64)
        row_of[ids] = np.arange(len(ids))
        w = tok[ids]
        row = dict(characters=int(len(ids)), share_of_test_tokens_in_face=float(w.sum() / tok.sum()), readers={})
        c0, _ = nearest(F.normalize(torch.from_numpy(imgs).float().flatten(1), dim=-1), raw_known)
        c1, _ = nearest(eye1.describe(imgs), known1)
        c2, s2 = nearest(eye2.look(imgs), known2, match=eye2.match)
        for key, c in (("raw_pixels", c0), ("e39_eye", c1), ("eye", c2)):
            right = c[:, 0] == ids
            row["readers"][key] = dict(characters_recognised=float(right.mean()), tokens_recognised=float(w[right].sum() / w.sum()))
        row["readers"]["eye"]["right_sign_among_candidates"] = float((c2 == ids[:, None]).any(1).mean())
        inst, dinst = row_of[short].copy(), row_of[dev].copy()
        inst[0] = dinst[0] = -1
        row["readers"]["eye_with_context"] = with_context(short, inst, c2, s2, dinst, c2, s2)
        row["seconds"] = round(time.time() - t0)
        res["faces"][name] = row
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: ({a: {x: (round(z, 4) if isinstance(z, float) else z) for x, z in b.items() if x != "minus_canonical"} | ({"above": round(b["minus_canonical"]["mean"], 3)} if "minus_canonical" in b else {}) for a, b in v.items()} if k == "readers" else v) for k, v in row.items()}), flush=True)

    # secondary: the forms of E39 again with the new eye (not blind for the serif face)
    hc, hl, hr = e33.handwriting()
    tc, tl, te, tr = e33.historic(omega)
    extra, extra_label = [], []
    for imgs, lab in [(hc[hr == e33.TRAIN], hl[hr == e33.TRAIN].astype(np.int64))] + [(tc[(te == e) & (tr == e33.TRAIN)], tl[(te == e) & (tr == e33.TRAIN)].astype(np.int64)) for e in range(len(ERAS))]:
        feats = eye2.look(imgs).numpy()
        order = np.argsort(lab, kind="stable")
        cut = np.flatnonzero(np.r_[True, lab[order][1:] != lab[order][:-1]])
        sums = torch.from_numpy(np.add.reduceat(feats[order], cut, axis=0))
        count = torch.from_numpy(np.diff(np.r_[cut, len(order)]).astype(np.float32))[:, None]
        extra.append(torch.cat([F.normalize(sums[:, :-6], dim=-1), sums[:, -6:] / count], 1))  # mean shape, renormalised; mean pose
        extra_label.append(lab[order][cut])
    memory, memory_label = torch.cat([known2] + extra), np.concatenate([np.arange(n)] + extra_label)
    forms = {}
    for name, (_, _, role) in e30.FACES.items():
        if role.startswith("held-out"):
            ids = np.flatnonzero(has[name])
            forms[name] = (role, cells[name][ids], ids, cells[name][ids], ids)
    forms["handwriting"] = ("handwriting", hc[hr == e33.TEST], hl[hr == e33.TEST].astype(np.int64), hc[hr == e33.DEV], hl[hr == e33.DEV].astype(np.int64))
    for e, era in enumerate(ERAS):
        a, b = (te == e) & (tr == e33.TEST), (te == e) & (tr == e33.DEV)
        forms[era] = ("historic", tc[a], tl[a].astype(np.int64), tc[b], tl[b].astype(np.int64))
    y = test[1:]
    for f, (name, (kind, ti, tl_, di, dl_)) in enumerate(forms.items()):
        if name in res["e39_forms"]:
            continue
        inst = e33.lay_out(test, tl_, n, e33.SEED + 10 * f)  # the pages of E33 and E39
        inst[0] = -1
        shown = inst[1:] >= 0
        dinst = e33.lay_out(dev, dl_, n, e33.SEED + 10 * f + 1)
        dinst[0] = -1
        q, dq = eye2.look(ti), eye2.look(di)
        row = dict(kind=kind, test_images=int(len(ti)), share_of_test_tokens_in_form=float(shown.mean()), readers={})
        sets = [("eye", known2, None)] if kind != "historic" else []
        sets += [("eye_examples", memory, memory_label)] if kind in ("handwriting", "historic") else []
        for key, protos, labels in sets:
            cand, sim = nearest(q, protos, labels=labels, match=eye2.match)
            h = np.where(inst >= 0, cand[np.maximum(inst, 0), 0], test)
            row["readers"][key] = dict(images_recognised=float((cand[:, 0] == tl_).mean()), tokens_recognised=float((h[1:] == y)[shown].mean()), **bits_above(h, test))
            dcand, dsim = nearest(dq, protos, labels=labels, match=eye2.match)
            row["readers"][key + "_with_context"] = with_context(short, inst[: len(short)], cand, sim, dinst, dcand, dsim)
        res["e39_forms"][name] = row
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: ({a: {x: (round(z, 4) if isinstance(z, float) else z) for x, z in b.items() if x != "minus_canonical"} | {"above": round(b["minus_canonical"]["mean"], 3)} for a, b in v.items()} if k == "readers" else v) for k, v in row.items()}), flush=True)
    Fa = res["faces"]
    better = sum(v["readers"]["eye"]["tokens_recognised"] > v["readers"]["e39_eye"]["tokens_recognised"] for v in Fa.values())
    ctx = np.array([v["readers"]["eye_with_context"]["tokens_recognised"] for v in Fa.values()])
    above = np.array([v["readers"]["eye_with_context"]["minus_canonical"]["mean"] for v in Fa.values()])
    res["summary"] = dict(faces=len(Fa), faces_where_new_eye_reads_more_tokens=int(better), median_tokens_with_context=float(np.median(ctx)), faces_within_0p20_bits=int((above <= 0.20).sum()),
                          median_tokens={k: float(np.median([v["readers"][k]["tokens_recognised"] for v in Fa.values()])) for k in ("raw_pixels", "e39_eye", "eye")},
                          median_characters={k: float(np.median([v["readers"][k]["characters_recognised"] for v in Fa.values()])) for k in ("raw_pixels", "e39_eye", "eye")})
    res["predictions"] = dict(more_tokens_on_at_least_40=bool(better >= 40), median_with_context_at_least_97=bool(np.median(ctx) >= 0.97), at_least_35_within_0p20_bits=bool((above <= 0.20).sum() >= 35))
    res["decisions"] = dict(keeping_the_pose_is_right=res["predictions"]["more_tokens_on_at_least_40"],
                            reads_typefaces_never_seen=bool(res["predictions"]["median_with_context_at_least_97"] and res["predictions"]["at_least_35_within_0p20_bits"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=res["summary"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
