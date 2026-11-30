"""E49 (references/page_decides_protocol.md): the page decides. On faces and pages
never used: the rule of E45 (A), with the slant taken out inside the eye's frame (B),
the new page rule (C), both (D), and D with each of its four parts removed.

  python3 scripts/e49_page_decides.py latin     38 fresh Latin faces
  python3 scripts/e49_page_decides.py chinese   the 11 fresh Chinese faces of E43
  python3 scripts/e49_page_decides.py           both, then the result

Writes references/evidence/e49_page_decides/result.json; saved face by face.
"""

import hashlib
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
import e47_english as e47  # noqa: E402
from ilm import settle  # noqa: E402
from ilm.eye import Eye, nearest, slant, slant_moments  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402

EVID, FONTS = ROOT / "references/evidence/e49_page_decides", ROOT / "data/fonts/latin"
CTX, ROUNDS, PAGE = e14.CTX, 3, 512
TEXT = {"Crimson Text": "CrimsonText-%s.ttf", "PT Serif": "PT_Serif-Web-%s.ttf", "IBM Plex Serif": "IBMPlexSerif-%s.ttf", "Spectral": "Spectral-%s.ttf", "Fira Sans": "FiraSans-%s.ttf",
        "Lato": "Lato-%s.ttf", "PT Sans": "PT_Sans-Web-%s.ttf", "Titillium Web": "TitilliumWeb-%s.ttf", "Courier Prime": "CourierPrime-%s.ttf", "IBM Plex Mono": "IBMPlexMono-%s.ttf",
        "Space Mono": "SpaceMono-%s.ttf", "Anonymous Pro": "AnonymousPro-%s.ttf", "Old Standard": "OldStandard-%s.ttf"}
LATIN = {**{f"{k}{'' if s == 'Regular' else ' Italic'}": v % s for k, v in TEXT.items() for s in ("Regular", "Italic")},
         "Playfair Display": "PlayfairDisplay[wght].ttf", "Playfair Display Italic": "PlayfairDisplay-Italic[wght].ttf"}
SCRIPT = {"Patrick Hand": "PatrickHand-Regular.ttf", "Indie Flower": "IndieFlower-Regular.ttf", "Kalam": "Kalam-Regular.ttf", "Caveat": "Caveat[wght].ttf", "Dancing Script": "DancingScript[wght].ttf",
          "Special Elite": "SpecialElite-Regular.ttf", "UnifrakturMaguntia": "UnifrakturMaguntia-Book.ttf", "Abril Fatface": "AbrilFatface-Regular.ttf", "Bebas Neue": "BebasNeue-Regular.ttf",
          "Press Start 2P": "PressStart2P-Regular.ttf"}
PARTS = {"without_both_sides": dict(both=False), "without_once": dict(once=False), "without_any_sign": dict(opened=False), "without_one_sign_per_form": dict(injective=False)}


def read_face(eye, known, base, mem, eps, n, cells, ids, short, dpage, reference, parts=True):
    """Every arm for one face. cells: the face's cell of each character in ids."""
    _, keep, form = np.unique(cells.reshape(len(cells), -1), axis=0, return_index=True, return_inverse=True)
    form = form.reshape(-1)
    pictures = cells[keep]  # a form is a distinct picture
    form_of = -np.ones(n, np.int64)
    form_of[ids] = form
    inst, dinst = form_of[short].copy(), form_of[dpage].copy()
    inst[0] = dinst[0] = -1
    shown, dshown = inst[1:] >= 0, dinst[1:] >= 0
    on = np.unique(inst[inst >= 0])  # forms on the page, renumbered
    sub = -np.ones(len(pictures), np.int64)
    sub[on] = np.arange(len(on))
    pinst = np.where(inst >= 0, sub[np.maximum(inst, 0)], -1)
    mom = slant_moments(pictures)
    count = lambda page: np.bincount(page[page >= 0], minlength=len(pictures)).astype(np.float64)
    measured = dict(page=slant(mom, count(inst[1:])) - reference, development=slant(mom, count(dinst[1:])) - reference)
    acc = lambda h: float((h[1:] == short[1:])[shown].mean())
    Wi = e14.windows(pinst)

    def left(hist):
        Wh = e14.windows(hist)
        for j in range(1, CTX + 1):
            m = np.flatnonzero(Wi[:, j] >= 0)
            if len(m):
                yield m * CTX + j, e19.dense_at(base, Wh[m], j)

    right = lambda hist, t, C: settle.right_log_probs(mem, eps, n, hist, t, C)
    out = dict(characters=int(len(ids)), forms=int(len(pictures)), forms_on_page=int(len(on)), slant=measured)
    for tag, t_page, t_dev in (("", 0.0, 0.0), ("_slant", measured["page"], measured["development"])):
        c0 = time.process_time()
        q = eye.look(pictures, t_page)
        cand, sim = nearest(q, known, match=eye.match)
        dcand, dsim = (cand, sim) if t_dev == t_page else nearest(eye.look(pictures, t_dev), known, match=eye.match)
        best = None
        for b in e19.BETAS:
            h = e33.read_tokens(base, dpage, dinst, dcand, dsim, b)
            a = float((h[1:] == dpage[1:])[dshown].mean())
            best = (a, b) if best is None or a > best[0] else best
        beta = best[1]
        first = e33.read_tokens(base, short, inst, cand, sim, beta)
        pc, ps = cand[on], (beta / e33.TAU) * sim[on].astype(np.float64)
        full = ((beta / e33.TAU) * eye.match(q[on], known).numpy()).astype(np.float32)
        c1 = time.process_time()
        h = first
        for _ in range(ROUNDS):
            h, _ = settle.sweep(h, pinst, left, n, cand=pc, shape=ps)
        c2 = time.process_time()
        joint = settle.joint_score(mem, eps, n, pinst, full)
        hf, done = settle.settle(first, pinst, left, n, full, right, joint, rounds=ROUNDS)
        c3 = time.process_time()
        out["first" + tag] = acc(first)
        out["e45" + tag] = acc(h)
        out["page_decides" + tag] = acc(hf)
        out["rounds" + tag] = done
        out["beta" + tag] = beta
        out["cpu_seconds" + tag] = dict(first=round(c1 - c0, 1), e45=round(c2 - c1, 1), page_decides=round(c3 - c2, 1))
        if parts and tag:
            for name, kw in PARTS.items():
                hp, dp = settle.settle(first, pinst, left, n, full, right, joint, rounds=ROUNDS, cand=pc, shape=ps, **kw)
                out[name] = acc(hp)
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
    reader = Reader.load(kept) if (kept / "params.json").exists() else Reader.build(tr, vocab, dv, log=lambda *_: None)
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
    canonical = reader.cells()
    known = eye.look(canonical)
    inked = canonical.reshape(n, -1).max(1) > 0
    reference = slant(slant_moments(canonical), np.bincount(tr, minlength=n) * inked)
    base = CountBase(reader.mem, n, reader.par)
    short, dpage = te[2 * PAGE * CTX : 3 * PAGE * CTX + 1], dv[: e47.DEV_WINDOWS * CTX + 1]
    for name, file in {**LATIN, **SCRIPT}.items():
        path = FONTS / file
        if name in res["latin"] or not path.exists():
            continue
        t0 = time.time()
        cells, has = e47.cells_in(str(path), vocab)
        ids = np.flatnonzero(has)
        r = read_face(eye, known, base, reader.mem, reader.par["eps"], n, cells[ids], ids, short, dpage, reference)
        r.update(kind="script or display" if name in SCRIPT else ("italic" if name.endswith("Italic") else "upright"), file=file, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 stated_slant=float(np.tan(np.radians(float(TTFont(str(path), lazy=True)["post"].italicAngle)))), seconds=round(time.time() - t0))
        res["latin"][name] = r
        save()
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("first", "e45", "e45_slant", "page_decides", "page_decides_slant", "rounds_slant", "seconds")}), flush=True)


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
    short, dpage = test[PAGE * CTX : 2 * PAGE * CTX + 1], dev_full[: e33.DEV_WINDOWS * CTX + 1]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    cells, has = e43.render_fresh(omega, canonical, fresh)
    for stage in ("arms", "parts"):  # the four arms for every face first, then the parts
        for name in fresh:
            got = res["chinese"].get(name)
            if (stage == "arms" and got) or (stage == "parts" and "without_once" in got):
                continue
            t0 = time.time()
            ids = np.flatnonzero(has[name])
            r = read_face(eye, known, base, mem, par["eps"], n, cells[name][ids], ids, short, dpage, reference, parts=stage == "parts")
            r["seconds"] = round(time.time() - t0)
            res["chinese"][name] = r
            save()
            print(stage, name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("first", "e45", "e45_slant", "page_decides", "page_decides_slant", "rounds", "seconds")}), flush=True)


def main():
    torch.set_num_threads(2)
    out, partial = EVID / "result.json", EVID / "partial.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/page_decides_protocol.md", latin={}, chinese={})

    def save():  # the two halves may run as two processes: each adds its own faces to what is on disk
        if partial.exists():
            disk = json.loads(partial.read_text())
            for half in ("latin", "chinese"):
                res[half] = {**disk.get(half, {}), **res[half]}
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        tmp.replace(partial)

    part = sys.argv[1] if len(sys.argv) > 1 else "both"
    if part in ("latin", "both"):
        latin(res, save)
    if part in ("chinese", "both"):
        chinese(res, save)
    save()
    L, C = res["latin"], res["chinese"]
    if len(L) < sum((FONTS / f).exists() for f in {**LATIN, **SCRIPT}.values()) or len(C) < 11 or any("without_once" not in v for v in C.values()):
        return
    med = lambda rows, key: float(np.median([r[key] for r in rows]))
    up, it, sd = ([v for v in L.values() if v["kind"] == k] for k in ("upright", "italic", "script or display"))
    text = up + it
    keys = ("first", "e45", "e45_slant", "page_decides", "page_decides_slant", *PARTS)
    S = dict(upright={k: med(up, k) for k in keys}, italic={k: med(it, k) for k in keys}, script_or_display={k: med(sd, k) for k in keys}, chinese={k: med(C.values(), k) for k in keys},
             italic_better_with_slant=int(sum(v["e45_slant"] > v["e45"] for v in it)), italic_faces=len(it), text_faces=len(text),
             text_better_than_e45=int(sum(v["page_decides_slant"] > v["e45"] for v in text)), chinese_better_than_e45=int(sum(v["page_decides"] > v["e45"] for v in C.values())),
             worst_fall_below_first=float(max(max(v["first"] - v["page_decides"], v["first_slant"] - v["page_decides_slant"]) for v in [*L.values(), *C.values()])),
             unifraktur=L.get("UnifrakturMaguntia", {}).get("page_decides_slant"))
    res["summary"] = S
    P = dict(slant=bool(S["italic_better_with_slant"] == S["italic_faces"] and abs(S["upright"]["e45_slant"] - S["upright"]["e45"]) < 0.003 and abs(S["chinese"]["e45_slant"] - S["chinese"]["e45"]) < 0.003),
             latin_text=bool(S["upright"]["page_decides_slant"] >= 0.995 and S["italic"]["page_decides_slant"] >= 0.99 and S["text_better_than_e45"] >= 25),
             chinese=bool(S["chinese"]["page_decides"] >= 0.99 and S["chinese_better_than_e45"] >= 9),
             script_and_no_fall=bool(S["script_or_display"]["page_decides_slant"] >= 0.95 and S["worst_fall_below_first"] <= 0.01),
             unifraktur_below_90=bool(S["unifraktur"] is not None and S["unifraktur"] < 0.90))
    res["predictions"] = P
    res["decisions"] = dict(the_slant_goes_into_the_eye=P["slant"], the_page_decides=bool(P["latin_text"] and P["chinese"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=S, predictions=P, decisions=res["decisions"])))


if __name__ == "__main__":
    main()
