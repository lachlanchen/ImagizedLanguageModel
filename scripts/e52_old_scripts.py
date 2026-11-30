"""E52 (references/old_scripts_protocol.md): an old script, worked out from what is
certain. Every page is read by the rule of E50 (`settle.settle`) and by the change
(`settle.work_out`): old-script pages and handwriting pages from print alone and from
stored examples, and the Latin pages of E50 for harm.

  python3 scripts/e52_old_scripts.py chinese    old scripts, then handwriting
  python3 scripts/e52_old_scripts.py latin      the 2,016 pages of E50
  python3 scripts/e52_old_scripts.py            both, then the result

Writes references/evidence/e52_old_scripts/result.json; saved page by page.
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
from ilm.eye import Eye, by_sign, nearest, slant, slant_moments  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402

EVID = ROOT / "references/evidence/e52_old_scripts"
CTX, ROUNDS, BETA = e14.CTX, 3, 4.0
OLD_PAGE, HAND_PAGE, SAMPLES = (1536, 2048), (2048, 2560), list(range(44, 54))


def both_rules(first, pinst, base, mem, eps, n, full, right):
    """The reading by the rule of E50 and by the change, with what each did."""
    Wi = e14.windows(pinst)

    def left(hist):
        Wh = e14.windows(hist)
        for j in range(1, CTX + 1):
            m = np.flatnonzero(Wi[:, j] >= 0)
            if len(m):
                yield m * CTX + j, e19.dense_at(base, Wh[m], j)

    joint = settle.joint_score(mem, eps, n, pinst, full)
    a, done = settle.settle(first, pinst, left, n, full, right, joint, rounds=ROUNDS)
    b, note = settle.work_out(first, pinst, left, settle.kn_left(mem, eps, n, pinst), n, full, right, joint, rounds=ROUNDS)
    return a, done, b, note


def chinese(res, save):
    from prepare_evobc import ERAS

    from ilm.visual_lm.ptlm_memory import RunMemory

    Z, HAND = ROOT / "data/zh_glyph", ROOT / "data/hand"
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/result.json").read_text())["design"])
    known = eye.look(canonical)
    printed = canonical.reshape(n, -1).max(1) > 0
    z = np.load(ROOT / "models/eye_memory_zh/memory.npz")
    oidx = {c: i for i, c in enumerate(omega)}
    memory = torch.cat([known, torch.from_numpy(np.concatenate([z["shape"], z["pose"]], 1).astype(np.float32))])
    labels = np.concatenate([np.arange(n), np.array([oidx[chr(int(c))] for c in z["codepoint"]])])
    train_stream, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test"))
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base, eps = CountBase(mem, n, par), par["eps"]
    right = lambda hist, t, C: settle.right_log_probs(mem, eps, n, hist, t, C)

    def page(cells, label, short, readers):
        row_of = -np.ones(n, np.int64)
        row_of[label] = np.arange(len(label))
        inst = row_of[short].copy()
        inst[0] = -1
        shown = inst[1:] >= 0
        on = np.unique(inst[inst >= 0])
        sub = -np.ones(len(label), np.int64)
        sub[on] = np.arange(len(on))
        pinst = np.where(inst >= 0, sub[np.maximum(inst, 0)], -1)
        truth = label[on]
        acc = lambda h: float((h[1:] == short[1:])[shown].mean())
        q = eye.look(cells[on])
        out = dict(forms_on_page=int(len(on)), share_of_page=float(shown.mean()))
        for name, protos, lab in readers:
            cand, sim = nearest(q, protos, labels=lab, match=eye.match)
            first = e33.read_tokens(base, short, pinst, cand, sim, BETA)
            full = ((BETA / e33.TAU) * by_sign(q, protos, n, labels=lab, match=eye.match)).astype(np.float32)
            full[:, ~printed] = -1e4
            a, done, b, note = both_rules(first, pinst, base, mem, eps, n, full, right)
            out[name] = dict(forms_named_by_the_eye=float((cand[:, 0] == truth).mean()), first=acc(first), e50_rule=acc(a), rounds=done, with_the_change=acc(b), kept=note["kept"], joint=note["joint"])
        return out

    readers = (("print_alone", known, None), ("stored_examples", memory, labels))
    tc, tl, te, tr = e33.historic(omega)
    tl = tl.astype(np.int64)
    short = test[OLD_PAGE[0] * CTX : OLD_PAGE[1] * CTX + 1]
    for e, era in enumerate(ERAS):
        if era in res["old"]:
            continue
        t0 = time.time()
        idx = np.flatnonzero((te == e) & (tr == e33.TEST))
        _, first_of = np.unique(tl[idx], return_index=True)  # one test-role image per character: the first
        idx = idx[first_of]
        res["old"][era] = dict(page(tc[idx], tl[idx], short, readers), seconds=round(time.time() - t0))
        save()
        r = res["old"][era]
        print(era, round(r["share_of_page"], 3), {k: (round(r[k]["first"], 4), round(r[k]["e50_rule"], 4), round(r[k]["with_the_change"], 4), r[k]["kept"]) for k in ("print_alone", "stored_examples")}, flush=True)
    cells, char, sample = np.load(HAND / "cells.npy"), np.load(HAND / "char.npy").astype(np.int64), np.load(HAND / "sample.npy")
    inked = cells.reshape(len(cells), -1).max(1) > 0
    short = test[HAND_PAGE[0] * CTX : HAND_PAGE[1] * CTX + 1]
    for k in SAMPLES:
        if str(k) in res["hand"]:
            continue
        t0 = time.time()
        idx = np.flatnonzero((sample == k) & inked)
        res["hand"][str(k)] = dict(page(cells[idx], char[idx], short, readers[:1]), seconds=round(time.time() - t0))
        save()
        r = res["hand"][str(k)]["print_alone"]
        print("hand", k, round(r["first"], 4), round(r["e50_rule"], 4), round(r["with_the_change"], 4), r["kept"], flush=True)


def latin(res, save):
    import e47_english as e47
    import e50_page_length as e50

    from ilm.reader import Reader

    reader = Reader.load(ROOT / "models/reader_en")
    vocab, n = reader.vocab, len(reader.vocab)
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda t: np.array([index.get(c, 0) for c in t], np.int64)
    tr, te = enc(e47.text_of("train")), enc(e47.text_of("test"))
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
    canonical = reader.cells()
    known = eye.look(canonical)
    printed = canonical.reshape(n, -1).max(1) > 0
    reference = slant(slant_moments(canonical), np.bincount(tr, minlength=n) * printed)
    base, eps = CountBase(reader.mem, n, reader.par), reader.par["eps"]
    right = lambda hist, t, C: settle.right_log_probs(reader.mem, eps, n, hist, t, C)
    for name, file in {**e50.TEXT, **e50.SCRIPT}.items():
        path = e50.FONTS / file
        if name in res["latin"] or not path.exists():
            continue
        t0 = time.time()
        cells, has = e47.cells_in(str(path), vocab)
        ids = np.flatnonzero(has)
        _, keep, form = np.unique(cells[ids].reshape(len(ids), -1), axis=0, return_index=True, return_inverse=True)
        pictures = cells[ids][keep]
        form_of = -np.ones(n, np.int64)
        form_of[ids] = form.reshape(-1)
        mom = slant_moments(pictures)
        pages = {}
        for start in e50.STARTS:
            for w in e50.WINDOWS:
                short = te[start * CTX : (start + w) * CTX + 1]
                inst = form_of[short].copy()
                inst[0] = -1
                shown = inst[1:] >= 0
                on = np.unique(inst[inst >= 0])
                sub = -np.ones(len(pictures), np.int64)
                sub[on] = np.arange(len(on))
                pinst = np.where(inst >= 0, sub[np.maximum(inst, 0)], -1)
                acc = lambda h: float((h[1:] == short[1:])[shown].mean())
                q = eye.look(pictures, slant(mom, np.bincount(inst[1:][shown], minlength=len(pictures)).astype(np.float64)) - reference)
                cand, sim = nearest(q, known, match=eye.match)
                first = e33.read_tokens(base, short, inst, cand, sim, BETA)
                full = ((BETA / e33.TAU) * eye.match(q[on], known).numpy()).astype(np.float32)
                full[:, ~printed] = -1e4
                a, _, b, note = both_rules(first, pinst, base, reader.mem, eps, n, full, right)
                pages[f"{start}:{w * CTX}"] = dict(first=acc(first), e50_rule=acc(a), with_the_change=acc(b), kept=note["kept"])
        res["latin"][name] = dict(kind="script or display" if name in e50.SCRIPT else "text", pages=pages, seconds=round(time.time() - t0))
        save()
        print(name, round(float(np.mean([p["e50_rule"] for p in pages.values()])), 4), round(float(np.mean([p["with_the_change"] for p in pages.values()])), 4), res["latin"][name]["seconds"], flush=True)


def main():
    torch.set_num_threads(2)
    out, partial = EVID / "result.json", EVID / "partial.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/old_scripts_protocol.md", shape_weight=BETA, old={}, hand={}, latin={})

    def save():  # the halves may run as two processes: each adds its own pages to what is on disk
        if partial.exists():
            disk = json.loads(partial.read_text())
            for half in ("old", "hand", "latin"):
                res[half] = {**disk.get(half, {}), **res[half]}
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        tmp.replace(partial)

    part = sys.argv[1] if len(sys.argv) > 1 else "both"
    if part in ("chinese", "both"):
        chinese(res, save)
    if part in ("latin", "both"):
        latin(res, save)
    save()
    O, H, L = res["old"], res["hand"], res["latin"]
    if len(O) < 6 or len(H) < len(SAMPLES) or len(L) < 42:
        return
    col = lambda rows, reader, key: np.array([v[reader][key] for v in rows.values()])
    S = dict(old={reader: dict(median_first=float(np.median(col(O, reader, "first"))), median_e50_rule=float(np.median(col(O, reader, "e50_rule"))), median_with_the_change=float(np.median(col(O, reader, "with_the_change"))),
                               lowest_with_the_change=float(col(O, reader, "with_the_change").min()), largest_loss=float((col(O, reader, "e50_rule") - col(O, reader, "with_the_change")).max()),
                               largest_gain=float((col(O, reader, "with_the_change") - col(O, reader, "e50_rule")).max())) for reader in ("print_alone", "stored_examples")},
             hand=dict(median_first=float(np.median(col(H, "print_alone", "first"))), median_e50_rule=float(np.median(col(H, "print_alone", "e50_rule"))), median_with_the_change=float(np.median(col(H, "print_alone", "with_the_change")))))
    lat = {}
    for kind in ("text", "script or display"):
        for c in (64, 128, 256, 512, 1024, 2048):
            v = np.array([[p["e50_rule"], p["with_the_change"]] for f in L.values() if f["kind"] == kind for k, p in f["pages"].items() if k.endswith(f":{c}")])
            lat[f"{kind}:{c}"] = dict(pages=int(len(v)), e50_rule=float(v[:, 0].mean()), with_the_change=float(v[:, 1].mean()))
    S["latin"] = lat
    S["latin_largest_loss"] = float(max(v["e50_rule"] - v["with_the_change"] for v in lat.values()))
    res["summary"] = S
    P = dict(old_from_print=bool(S["old"]["print_alone"]["median_with_the_change"] >= 0.85 and S["old"]["print_alone"]["lowest_with_the_change"] >= 0.70),
             change_against_e50=bool(S["old"]["print_alone"]["largest_loss"] <= 0.005 and S["old"]["print_alone"]["largest_gain"] >= 0.20),
             stored_examples=bool(S["old"]["stored_examples"]["median_with_the_change"] >= 0.95 and S["old"]["stored_examples"]["largest_loss"] <= 0.01),
             handwriting=bool(S["hand"]["median_with_the_change"] >= 0.93 and S["hand"]["median_with_the_change"] - S["hand"]["median_e50_rule"] >= 0.015),
             latin_no_harm=bool(S["latin_largest_loss"] <= 0.002))
    res["predictions"] = P
    res["decisions"] = dict(an_old_script_is_read_from_print_when_part_is_known=P["old_from_print"], working_out_both_ways_replaces_the_rule=bool(P["change_against_e50"] and P["stored_examples"] and P["latin_no_harm"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary={k: v for k, v in S.items() if k != "latin"}, predictions=P, decisions=res["decisions"])))


if __name__ == "__main__":
    main()
