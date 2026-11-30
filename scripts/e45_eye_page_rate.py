"""E45 (references/eye_page_rate_protocol.md): page consistency with the base rate
taken from the page. In one pass over the page as read, the reader's probability of
every sign is averaged over all shown positions; a form's evidence for a candidate
is its shape and that average once, and at each occurrence the log-ratio of the
in-context probability to the average.

Writes references/evidence/e45_eye_page_rate/result.json; saved face by face.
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
EVID, E40, E43 = ROOT / "references/evidence/e45_eye_page_rate", ROOT / "references/evidence/e40_eye_pose", ROOT / "references/evidence/e43_eye_selfcheck"
WINDOWS, CTX, ROUNDS = 512, e14.CTX, 3


def sweep(base, truth, inst, cand, shape, hist, n_vocab):
    """One pass over the page as read in `hist`: its evidence total, and the reading pooling proposes."""
    Wi, Wh = e14.windows(inst), e14.windows(hist)
    steps, total, rate = [], 0, np.zeros(n_vocab)
    for j in range(1, CTX + 1):
        m = np.flatnonzero(Wi[:, j] >= 0)
        if not len(m):
            continue
        ii, sign = Wi[m, j], Wh[m, j]
        P = e19.dense_at(base, Wh[m], j)
        rows = np.arange(len(m))
        rate += P.sum(0, dtype=np.float64)
        total += len(m)
        steps.append((ii, sign, np.log(np.maximum(P[rows[:, None], cand[ii]], 1e-30)), np.log(np.maximum(P[rows, sign], 1e-30))))
    log_rate = np.log(np.maximum(rate / max(total, 1), 1e-30))  # the reader's own average probability of each sign on this page
    prior = log_rate[cand]
    acc = np.zeros(cand.shape, np.float64)
    own, form_terms, seen = 0.0, np.zeros(len(cand)), np.zeros(len(cand))
    for ii, sign, lp, lp_own in steps:
        np.add.at(acc, ii, lp - prior[ii])
        own += float((lp_own - log_rate[sign]).sum())
        hit = cand[ii] == sign[:, None]
        k = hit.argmax(1)
        np.add.at(form_terms, ii, np.where(hit.any(1), shape[ii, k], shape[ii].min(1)) + log_rate[sign])
        np.add.at(seen, ii, 1)
    on_page = seen > 0
    j2 = own + float((form_terms[on_page] / seen[on_page]).sum())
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
        if beta is None:
            dshown = dinst[1:] >= 0
            best = None
            for b in e19.BETAS:
                h = e33.read_tokens(base, dev, dinst, cand, sim, b)
                acc = float((h[1:] == dev[1:])[dshown].mean())
                best = (acc, b) if best is None or acc > best[0] else best
            beta = best[1]
        shape = (beta / e33.TAU) * sim.astype(np.float64)
        chain, scores = [e33.read_tokens(base, short, inst, cand, sim, beta)], []
        for _ in range(ROUNDS + 1):
            j2, nxt = sweep(base, short, inst, cand, shape, chain[-1], n)
            scores.append(j2)
            chain.append(nxt)
        kept = 0
        while kept < ROUNDS and scores[kept + 1] > scores[kept]:
            kept += 1
        return dict(characters=int(len(ids)), beta=beta, first=scored(chain[0], inst), pooled=scored(chain[ROUNDS], inst), checked=scored(chain[kept], inst), rounds_kept=kept, J2=scores)

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/eye_page_rate_protocol.md", design=e40["design"], rounds=ROUNDS, context_windows=WINDOWS, earlier={}, fresh={})
    more_cells, more_has = e35.render_more(omega, canonical)
    for name in more_cells:
        if name not in res["earlier"]:
            t0 = time.time()
            res["earlier"][name] = dict(run(more_cells, more_has, name, beta=e40["faces"][name]["readers"]["eye_with_context"]["beta"]), seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print("earlier", name, json.dumps({k: (round(v["tokens_recognised"], 4) if isinstance(v, dict) else v) for k, v in res["earlier"][name].items() if k != "J2"}), flush=True)
    del more_cells, more_has
    cells, has = e43.render_fresh(omega, canonical, fresh_names)
    for name in fresh_names:
        if name not in res["fresh"]:
            t0 = time.time()
            res["fresh"][name] = dict(run(cells, has, name), seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print("fresh", name, json.dumps({k: (round(v["tokens_recognised"], 4) if isinstance(v, dict) else v) for k, v in res["fresh"][name].items() if k != "J2"}), flush=True)
    every = {**res["earlier"], **res["fresh"]}
    tok = {k: np.array([v[k]["tokens_recognised"] for v in every.values()]) for k in ("first", "pooled", "checked")}
    E = res["earlier"]
    et = {k: np.array([v[k]["tokens_recognised"] for v in E.values()]) for k in tok}
    ea = {k: np.array([v[k]["minus_canonical"]["mean"] for v in E.values()]) for k in tok}
    watch = ("MochiyPopOne-Regular.ttf", "LXGWMarkerGothic-Regular.ttf", "Huninn-Regular.ttf")
    res["summary"] = dict(faces=len(every), pooled_worse_than_first_by_more_than_a_point=int((tok["pooled"] < tok["first"] - 0.01).sum()), checked_worse_than_first_by_more_than_a_point=int((tok["checked"] < tok["first"] - 0.01).sum()),
                          pooled_better_than_first=int((tok["pooled"] > tok["first"]).sum()), checked_better_than_first=int((tok["checked"] > tok["first"]).sum()),
                          earlier_median_tokens={k: float(np.median(v)) for k, v in et.items()}, earlier_within_0p20_bits={k: int((v <= 0.20).sum()) for k, v in ea.items()},
                          earlier_at_97_or_more={k: int((v >= 0.97).sum()) for k, v in et.items()}, earlier_median_bits_above={k: float(np.median(v)) for k, v in ea.items()},
                          fresh_median_tokens={k: float(np.median([v[k]["tokens_recognised"] for v in res["fresh"].values()])) for k in tok},
                          watched={f: dict(first=E[f]["first"]["tokens_recognised"], pooled=E[f]["pooled"]["tokens_recognised"], checked=E[f]["checked"]["tokens_recognised"]) for f in watch})
    res["predictions"] = dict(at_most_three_faces_worse=bool(res["summary"]["pooled_worse_than_first_by_more_than_a_point"] <= 3),
                              the_three_watched_faces_not_worse=bool(all(E[f]["pooled"]["tokens_recognised"] >= E[f]["first"]["tokens_recognised"] - 0.01 for f in watch)),
                              median_at_least_e42=bool(np.median(et["pooled"]) >= 0.964))
    res["decisions"] = dict(the_base_rate_was_the_fault=bool(res["predictions"]["at_most_three_faces_worse"] and res["predictions"]["the_three_watched_faces_not_worse"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=res["summary"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
