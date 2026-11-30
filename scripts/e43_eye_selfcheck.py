"""E43 (references/eye_selfcheck_protocol.md): the reader keeps a pooled reading only
if it finds it more probable. J(reading) = fit of the shapes + log-probability of the
text under the frozen count system; a round of E42's pooling is kept only if J rises.
Scored on fresh faces (confirmatory) and on the 47 faces of E40 and E42 (not blind).

Writes references/evidence/e43_eye_selfcheck/result.json; saved face by face.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e12e_canonicalise as canon  # noqa: E402
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e33_one_layer as e33  # noqa: E402
import e35_font_coverage as e35  # noqa: E402
import e42_eye_consistency as e42  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z, FONTS = ROOT / "data/zh_glyph", ROOT / "data/fonts"
EVID, E40 = ROOT / "references/evidence/e43_eye_selfcheck", ROOT / "references/evidence/e40_eye_pose"
WINDOWS, CTX, ROUNDS = 512, e14.CTX, 3


def render_fresh(omega, canonical, names):
    kept = FONTS / "e43_cells.npz"
    if kept.exists():
        z = np.load(kept)
        return {n: z[f"c{i}"] for i, n in enumerate(names)}, {n: z[f"h{i}"] for i, n in enumerate(names)}
    from fontTools.ttLib import TTFont

    cells, has = {}, {}
    for name in names:
        path = str(FONTS / "fresh" / name)
        cmap = TTFont(path, lazy=True).getBestCmap()
        font = ImageFont.truetype(path, 28)
        out, ok = canonical.copy(), np.zeros(len(omega), bool)
        for i, c in enumerate(omega):
            if len(c) != 1 or not c.strip() or ord(c) not in cmap or c == "￼":
                continue
            im = Image.new("L", (32, 32), 0)
            d = ImageDraw.Draw(im)
            l, t, r, b = d.textbbox((0, 0), c, font=font)
            d.text(((32 - (r - l)) / 2 - l, (32 - (b - t)) / 2 - t), c, font=font, fill=255)
            a = np.asarray(im)
            if a.max() > 0:
                out[i], ok[i] = a, True
        cells[name], has[name] = out, ok
    np.savez_compressed(kept, **{f"c{i}": cells[n] for i, n in enumerate(names)}, **{f"h{i}": has[n] for i, n in enumerate(names)})
    return cells, has


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    e40 = json.loads((E40 / "result.json").read_text())
    fresh_names = json.loads((EVID / "fresh_faces.json").read_text())["faces"]
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    eye = Eye(**e40["design"])
    known = eye.look(canonical)
    train_stream, test, dev_full = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    counts = np.bincount(train_stream, minlength=n).astype(np.float64)
    log_prior = np.log((counts + 1) / (counts.sum() + n))
    short, dev = test[: WINDOWS * CTX + 1], dev_full[: e33.DEV_WINDOWS * CTX + 1]
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)

    def scored(h, inst):
        bits = e14.apply(canon.features(mem, h, short), par, n)
        m = len(bits)
        shown = inst[1:] >= 0
        return dict(tokens_recognised=float((h[1:] == short[1:])[shown].mean()), bits=float(bits.mean()), minus_canonical=boot(bits - modern[:m], art[:m], np.ones(m, bool)))

    def J(h, inst, cand, shape):
        """What the reader can compute without the answer: fit of the shapes plus log-probability of its own reading as text."""
        text = -float(e14.apply(e14.features(mem, h), par, n).sum()) * np.log(2)
        t = np.flatnonzero(inst >= 0)
        hit = cand[inst[t]] == h[t][:, None]
        fit = np.where(hit.any(1), shape[inst[t], hit.argmax(1)], shape[inst[t]].min(1))
        return text + float(fit.sum())

    def run(cells, has, name, beta=None):
        ids = np.flatnonzero(has[name])
        row_of = -np.ones(n, np.int64)
        row_of[ids] = np.arange(len(ids))
        inst, dinst = row_of[short].copy(), row_of[dev].copy()
        inst[0] = dinst[0] = -1
        cand, sim = nearest(eye.look(cells[name][ids]), known, match=eye.match)
        if beta is None:  # chosen on the development page, as in E40
            dshown = dinst[1:] >= 0
            best = None
            for b in e19.BETAS:
                h = e33.read_tokens(base, dev, dinst, cand, sim, b)
                acc = float((h[1:] == dev[1:])[dshown].mean())
                best = (acc, b) if best is None or acc > best[0] else best
            beta = best[1]
        shape = (beta / e33.TAU) * sim.astype(np.float64)
        first = e33.read_tokens(base, short, inst, cand, sim, beta)
        row = dict(characters=int(len(ids)), beta=beta, first=scored(first, inst), pooled=scored(e42.pooled(base, short, inst, cand, shape, log_prior, first), inst))
        cur, jcur, kept_rounds, trail = first, J(first, inst, cand, shape), 0, []
        trail.append(jcur)
        for _ in range(ROUNDS):
            nxt = e42.pooled(base, short, inst, cand, shape, log_prior, cur, rounds=1)
            jn = J(nxt, inst, cand, shape)
            trail.append(jn)
            if jn <= jcur:
                break
            cur, jcur, kept_rounds = nxt, jn, kept_rounds + 1
        row.update(checked=scored(cur, inst), rounds_kept=kept_rounds, J=trail)
        return row

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/eye_selfcheck_protocol.md", design=e40["design"], rounds=ROUNDS, context_windows=WINDOWS, fresh={}, earlier={})
    cells, has = render_fresh(omega, canonical, fresh_names)
    for name in fresh_names:
        if name not in res["fresh"]:
            t0 = time.time()
            res["fresh"][name] = dict(run(cells, has, name), seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            r = res["fresh"][name]
            print("fresh", name, json.dumps({k: (round(v["tokens_recognised"], 4) if isinstance(v, dict) else v) for k, v in r.items() if k != "J"}), flush=True)
    del cells, has
    more_cells, more_has = e35.render_more(omega, canonical)
    for name in more_cells:
        if name not in res["earlier"]:
            t0 = time.time()
            res["earlier"][name] = dict(run(more_cells, more_has, name, beta=e40["faces"][name]["readers"]["eye_with_context"]["beta"]), seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            r = res["earlier"][name]
            print("earlier", name, json.dumps({k: (round(v["tokens_recognised"], 4) if isinstance(v, dict) else v) for k, v in r.items() if k != "J"}), flush=True)
    summary = {}
    for group in ("fresh", "earlier"):
        G = res[group]
        tok = {k: np.array([v[k]["tokens_recognised"] for v in G.values()]) for k in ("first", "pooled", "checked")}
        above = {k: np.array([v[k]["minus_canonical"]["mean"] for v in G.values()]) for k in tok}
        summary[group] = dict(faces=len(G), median_tokens={k: float(np.median(v)) for k, v in tok.items()}, median_bits_above={k: float(np.median(v)) for k, v in above.items()},
                              faces_within_0p20_bits={k: int((v <= 0.20).sum()) for k, v in above.items()},
                              checked_worse_than_first_by_more_than_a_point=int((tok["checked"] < tok["first"] - 0.01).sum()), checked_better_than_first=int((tok["checked"] > tok["first"]).sum()),
                              pooled_worse_than_first_by_more_than_a_point=int((tok["pooled"] < tok["first"] - 0.01).sum()))
    res["summary"] = summary
    E = res["earlier"]
    collapsed = ("RampartOne-Regular.ttf", "DelaGothicOne-Regular.ttf", "WDXLLubrifontTC-Regular.ttf")
    res["predictions"] = dict(
        no_face_worse_by_more_than_a_point=bool(summary["fresh"]["checked_worse_than_first_by_more_than_a_point"] == 0 and summary["earlier"]["checked_worse_than_first_by_more_than_a_point"] == 0),
        fresh_median_up_by_a_point=bool(summary["fresh"]["median_tokens"]["checked"] >= summary["fresh"]["median_tokens"]["first"] + 0.01),
        the_three_collapses_do_not_happen=bool(all(E[f]["checked"]["tokens_recognised"] >= E[f]["first"]["tokens_recognised"] - 0.01 for f in collapsed)))
    res["decisions"] = dict(gets_used_to_a_typeface_safely=bool(res["predictions"]["no_face_worse_by_more_than_a_point"] and res["predictions"]["fresh_median_up_by_a_point"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=summary, predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
