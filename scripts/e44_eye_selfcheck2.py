"""E44 (references/eye_selfcheck2_protocol.md): the self-check with every piece of
evidence counted once. J2(reading) = for each form on the page, its shape and base
rate once, and at each of its occurrences log p(sign | context) - log P(sign): E42's
objective evaluated on the reading itself. A pooling round is kept only if J2 rises.

Writes references/evidence/e44_eye_selfcheck2/result.json; saved face by face.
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
import e35_font_coverage as e35  # noqa: E402
import e43_eye_selfcheck as e43  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID, E40, E43 = ROOT / "references/evidence/e44_eye_selfcheck2", ROOT / "references/evidence/e40_eye_pose", ROOT / "references/evidence/e43_eye_selfcheck"
WINDOWS, CTX, ROUNDS = 512, e14.CTX, 3


def sweep(base, truth, inst, cand, shape, log_prior, hist):
    """One pass over the page as read in `hist`. Returns J2 of that reading and the
    reading pooling proposes from it."""
    Wi, Wh = e14.windows(inst), e14.windows(hist)
    prior = log_prior[cand]
    acc = np.zeros(cand.shape, np.float64)
    own, form_terms, seen = 0.0, np.zeros(len(cand)), np.zeros(len(cand))
    for j in range(1, CTX + 1):
        m = np.flatnonzero(Wi[:, j] >= 0)
        if not len(m):
            continue
        ii, sign = Wi[m, j], Wh[m, j]
        P = e19.dense_at(base, Wh[m], j)
        rows = np.arange(len(m))
        np.add.at(acc, ii, np.log(np.maximum(P[rows[:, None], cand[ii]], 1e-30)) - prior[ii])
        own += float((np.log(np.maximum(P[rows, sign], 1e-30)) - log_prior[sign]).sum())
        hit = cand[ii] == sign[:, None]  # the reading's own sign for this occurrence, among the form's candidates
        k = hit.argmax(1)
        np.add.at(form_terms, ii, np.where(hit.any(1), shape[ii, k], shape[ii].min(1)) + log_prior[sign])
        np.add.at(seen, ii, 1)
    on_page = seen > 0
    j2 = own + float((form_terms[on_page] / seen[on_page]).sum())  # shape and base rate once per form (the mean over its occurrences when they differ)
    choice = cand[np.arange(len(cand)), (shape + prior + acc).argmax(1)]
    return j2, np.where(inst >= 0, choice[np.maximum(inst, 0)], truth)


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    e40 = json.loads((E40 / "result.json").read_text())
    fresh_names = json.loads((E43 / "fresh_faces.json").read_text())["faces"]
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

    def run(cells, has, name, beta=None):
        ids = np.flatnonzero(has[name])
        row_of = -np.ones(n, np.int64)
        row_of[ids] = np.arange(len(ids))
        inst, dinst = row_of[short].copy(), row_of[dev].copy()
        inst[0] = dinst[0] = -1
        cand, sim = nearest(eye.look(cells[name][ids]), known, match=eye.match)
        if beta is None:  # chosen on the development page, as in E40 and E43
            dshown = dinst[1:] >= 0
            best = None
            for b in e19.BETAS:
                h = e33.read_tokens(base, dev, dinst, cand, sim, b)
                acc = float((h[1:] == dev[1:])[dshown].mean())
                best = (acc, b) if best is None or acc > best[0] else best
            beta = best[1]
        shape = (beta / e33.TAU) * sim.astype(np.float64)
        chain = [e33.read_tokens(base, short, inst, cand, sim, beta)]
        scores = []
        for _ in range(ROUNDS + 1):  # J2 of each reading in the chain, and the next proposal
            j2, nxt = sweep(base, short, inst, cand, shape, log_prior, chain[-1])
            scores.append(j2)
            chain.append(nxt)
        kept = 0
        while kept < ROUNDS and scores[kept + 1] > scores[kept]:
            kept += 1
        return dict(characters=int(len(ids)), beta=beta, first=scored(chain[0], inst), pooled=scored(chain[ROUNDS], inst), checked=scored(chain[kept], inst), rounds_kept=kept, J2=scores)

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/eye_selfcheck2_protocol.md", design=e40["design"], rounds=ROUNDS, context_windows=WINDOWS, fresh={}, earlier={})
    cells, has = e43.render_fresh(omega, canonical, fresh_names)
    for name in fresh_names:
        if name not in res["fresh"]:
            t0 = time.time()
            res["fresh"][name] = dict(run(cells, has, name), seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print("fresh", name, json.dumps({k: (round(v["tokens_recognised"], 4) if isinstance(v, dict) else v) for k, v in res["fresh"][name].items() if k != "J2"}), flush=True)
    del cells, has
    more_cells, more_has = e35.render_more(omega, canonical)
    for name in more_cells:
        if name not in res["earlier"]:
            t0 = time.time()
            res["earlier"][name] = dict(run(more_cells, more_has, name, beta=e40["faces"][name]["readers"]["eye_with_context"]["beta"]), seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print("earlier", name, json.dumps({k: (round(v["tokens_recognised"], 4) if isinstance(v, dict) else v) for k, v in res["earlier"][name].items() if k != "J2"}), flush=True)
    every = {**res["fresh"], **res["earlier"]}
    tok = {k: np.array([v[k]["tokens_recognised"] for v in every.values()]) for k in ("first", "pooled", "checked")}
    above = {k: np.array([v[k]["minus_canonical"]["mean"] for v in every.values()]) for k in tok}
    gained = (tok["pooled"] - tok["first"]) > 0.01
    kept_share = float(((tok["checked"] - tok["first"])[gained] / (tok["pooled"] - tok["first"])[gained]).mean()) if gained.any() else None
    collapsed = ("RampartOne-Regular.ttf", "DelaGothicOne-Regular.ttf", "WDXLLubrifontTC-Regular.ttf")
    E = res["earlier"]
    res["summary"] = dict(faces=len(every), median_tokens={k: float(np.median(v)) for k, v in tok.items()}, median_bits_above={k: float(np.median(v)) for k, v in above.items()},
                          faces_within_0p20_bits={k: int((v <= 0.20).sum()) for k, v in above.items()}, faces_at_97_or_more={k: int((v >= 0.97).sum()) for k, v in tok.items()},
                          checked_worse_than_first_by_more_than_a_point=int((tok["checked"] < tok["first"] - 0.01).sum()), checked_better_than_first=int((tok["checked"] > tok["first"]).sum()),
                          faces_where_pooling_gained_more_than_a_point=int(gained.sum()), mean_share_of_that_gain_kept=kept_share,
                          fresh_median_tokens={k: float(np.median([v[k]["tokens_recognised"] for v in res["fresh"].values()])) for k in tok})
    res["predictions"] = dict(no_face_worse_by_more_than_a_point=bool((tok["checked"] >= tok["first"] - 0.01).all()), keeps_three_quarters_of_the_gain=bool(kept_share is not None and kept_share >= 0.75),
                              the_three_collapses_do_not_happen=bool(all(E[f]["checked"]["tokens_recognised"] >= E[f]["first"]["tokens_recognised"] - 0.01 for f in collapsed)))
    res["decisions"] = dict(gets_used_to_a_typeface_safely=bool(all(res["predictions"].values())))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=res["summary"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
