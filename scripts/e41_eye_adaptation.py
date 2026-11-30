"""E41 (references/eye_adaptation_protocol.md): the reader gets used to the page.
A: the eye's similarities become probabilities by one temperature fitted on
development cells, and the reader applies Bayes' rule. B: every form on the page is
given the sign that the evidence of all its occurrences favours, and the page is
read again (three rounds). Scored on the 47 faces and pages of E40.

Writes references/evidence/e41_eye_adaptation/result.json; saved face by face.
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
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID, E40 = ROOT / "references/evidence/e41_eye_adaptation", ROOT / "references/evidence/e40_eye_pose"
WINDOWS, CTX, ROUNDS, DEV_CHARS, SEED, K = 512, e14.CTX, 3, 2000, 20261141, 16
TEMPERATURES = np.exp(np.linspace(np.log(0.002), np.log(0.5), 56))


def fit_temperature(S, truth):
    """The temperature at which exp(similarity / T), normalised over all signs, gives the true signs most probability."""
    S = torch.as_tensor(S, dtype=torch.float32)
    idx = torch.as_tensor(truth)[:, None]
    nll = []
    for t in TEMPERATURES:  # in pieces: the whole matrix in double precision does not fit beside the other jobs
        total = 0.0
        for a in range(0, len(S), 1024):
            total -= float(torch.log_softmax(S[a : a + 1024].double() / t, 1).gather(1, idx[a : a + 1024]).sum())
        nll.append(total / len(S))
    k = int(np.argmin(nll))
    return float(TEMPERATURES[k]), float(nll[k]) / np.log(2), bool(0 < k < len(TEMPERATURES) - 1)


def calibrated(eye, seen, known, T, labels=None, chunk=1024):
    """The 16 most probable signs of each cell and their log-probabilities under the temperature T."""
    cand, logp = np.zeros((len(seen), K), np.int64), np.zeros((len(seen), K), np.float32)
    for a in range(0, len(seen), chunk):
        S = eye.match(seen[a : a + chunk], known).double()
        if labels is not None:
            best = torch.full((S.shape[0], int(labels.max()) + 1), -1e9, dtype=torch.float64)
            best.scatter_reduce_(1, torch.as_tensor(labels)[None].expand(S.shape[0], -1), S, reduce="amax")
            S = best
        L = torch.log_softmax(S / T, 1).numpy()
        part = np.sort(np.argpartition(-L, K, axis=1)[:, :K], axis=1)
        pl = np.take_along_axis(L, part, 1)
        o = np.argsort(-pl, axis=1, kind="stable")
        cand[a : a + chunk], logp[a : a + chunk] = np.take_along_axis(part, o, 1), np.take_along_axis(pl, o, 1)
    return cand, logp


def pooled(base, truth, inst, cand, shape, weight, first, rounds=ROUNDS):
    """Page consistency. `shape` is each form's evidence for its candidates (already
    in log units when weight is 1). Starting from the reading `first`, every form is
    given the candidate with the most evidence over all its occurrences."""
    hist = first.copy()
    Wy, Wi = e14.windows(truth), e14.windows(inst)
    for _ in range(rounds):
        Wh = e14.windows(hist)
        acc = np.zeros(cand.shape, np.float64)
        for j in range(1, CTX + 1):
            m = np.flatnonzero(Wi[:, j] >= 0)
            if not len(m):
                continue
            ii = Wi[m, j]
            P = e19.dense_at(base, Wh[m], j)
            np.add.at(acc, ii, np.log(np.maximum(P[np.arange(len(m))[:, None], cand[ii]], 1e-30)))
        choice = cand[np.arange(len(cand)), (weight * shape + acc).argmax(1)]
        hist = np.where(inst >= 0, choice[np.maximum(inst, 0)], truth)
    return hist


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
    cells, has = e30.render_faces(omega, canonical)
    eye = Eye(**e40["design"])
    known = eye.look(canonical)
    # A: one temperature, from development cells of the six development faces
    faces = [f for f, v in e30.FACES.items() if v[2] == "train" and f != "Noto Sans Regular"]
    rng = np.random.default_rng(SEED)
    S, truth = [], []
    for f in faces:
        ids = np.sort(rng.choice(np.flatnonzero(has[f]), DEV_CHARS, replace=False))
        S.append(eye.match(eye.look(cells[f][ids]), known))
        truth.append(ids)
    T, dev_bits, interior = fit_temperature(torch.cat(S), np.concatenate(truth))
    del S
    print(json.dumps(dict(temperature=T, development_bits_per_cell=dev_bits, inside_the_grid=interior)), flush=True)

    train_stream, test, dev_full = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    short = test[: WINDOWS * CTX + 1]
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)

    def scored(h, truth_, inst):
        bits = e14.apply(canon.features(mem, h, truth_), par, n)
        m = len(bits)
        shown = inst[1:] >= 0
        return dict(tokens_recognised=float((h[1:] == truth_[1:])[shown].mean()), bits=float(bits.mean()), minus_canonical=boot(bits - modern[:m], art[:m], np.ones(m, bool)))

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/eye_adaptation_protocol.md", design=e40["design"], temperature=T,
                                                                         temperature_inside_grid=interior, development_bits_per_cell=dev_bits, rounds=ROUNDS, context_windows=WINDOWS, faces={})
    more_cells, more_has = e35.render_more(omega, canonical)
    for name in more_cells:
        if name in res["faces"]:
            continue
        t0 = time.time()
        ids = np.flatnonzero(more_has[name])
        seen = eye.look(more_cells[name][ids])
        row_of = -np.ones(n, np.int64)
        row_of[ids] = np.arange(len(ids))
        inst = row_of[short].copy()
        inst[0] = -1
        beta = e40["faces"][name]["readers"]["eye_with_context"]["beta"]
        cand, sim = nearest(seen, known, match=eye.match)
        plain = e33.read_tokens(base, short, inst, cand, sim, beta)  # the E40 reading
        ccand, logp = calibrated(eye, seen, known, T)
        a_read = e33.read_tokens(base, short, inst, ccand, logp, e33.TAU)  # Bayes' rule: weight one on the log-probability
        row = dict(e40=scored(plain, short, inst), calibrated=scored(a_read, short, inst),
                   consistent=scored(pooled(base, short, inst, cand, sim, beta / e33.TAU, plain), short, inst),
                   both=scored(pooled(base, short, inst, ccand, logp, 1.0, a_read), short, inst), beta=beta, seconds=round(time.time() - t0))
        assert abs(row["e40"]["tokens_recognised"] - e40["faces"][name]["readers"]["eye_with_context"]["tokens_recognised"]) < 1e-9  # the same reading as E40's
        res["faces"][name] = row
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: (dict(tokens=round(v["tokens_recognised"], 4), above=round(v["minus_canonical"]["mean"], 3)) if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)

    # secondary: real handwriting from stored means, calibrated
    if "handwriting" not in res:
        hc, hl, hr = e33.handwriting()
        feats = eye.look(hc[hr == e33.TRAIN]).numpy()
        lab = hl[hr == e33.TRAIN].astype(np.int64)
        order = np.argsort(lab, kind="stable")
        cut = np.flatnonzero(np.r_[True, lab[order][1:] != lab[order][:-1]])
        sums = torch.from_numpy(np.add.reduceat(feats[order], cut, axis=0))
        count = torch.from_numpy(np.diff(np.r_[cut, len(order)]).astype(np.float32))[:, None]
        memory = torch.cat([known, torch.cat([F.normalize(sums[:, :-6], dim=-1), sums[:, -6:] / count], 1)])
        labels = np.concatenate([np.arange(n), lab[order][cut]])
        dq, dl = eye.look(hc[hr == e33.DEV]), hl[hr == e33.DEV].astype(np.int64)
        Sd = []
        for a in range(0, len(dq), 1024):
            Sx = eye.match(dq[a : a + 1024], memory)
            best = torch.full((Sx.shape[0], n), -1e9)
            best.scatter_reduce_(1, torch.as_tensor(labels)[None].expand(Sx.shape[0], -1), Sx, reduce="amax")
            Sd.append(best)
        Th, hbits, hin = fit_temperature(torch.cat(Sd), dl)
        del Sd
        ti, tl_ = hc[hr == e33.TEST], hl[hr == e33.TEST].astype(np.int64)
        inst = e33.lay_out(test, tl_, n, e33.SEED + 10 * 4)  # the handwriting page of E33 and E39 (fifth form)
        inst[0] = -1
        ccand, logp = calibrated(eye, eye.look(ti), memory, Th, labels=labels)
        h = e33.read_tokens(base, test, inst, ccand, logp, e33.TAU)
        res["handwriting"] = dict(temperature=Th, temperature_inside_grid=hin, development_bits_per_cell=hbits, images_recognised=float((ccand[:, 0] == tl_).mean()), **scored(h, test, inst))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print("handwriting", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["handwriting"].items() if k != "minus_canonical"}), "above", round(res["handwriting"]["minus_canonical"]["mean"], 3), flush=True)
    Fa = res["faces"]
    tok = {k: np.array([v[k]["tokens_recognised"] for v in Fa.values()]) for k in ("e40", "calibrated", "consistent", "both")}
    above = {k: np.array([v[k]["minus_canonical"]["mean"] for v in Fa.values()]) for k in tok}
    hard = tok["e40"] < 0.93
    res["summary"] = dict(faces=len(Fa), median_tokens={k: float(np.median(v)) for k, v in tok.items()}, faces_within_0p20_bits={k: int((v <= 0.20).sum()) for k, v in above.items()},
                          faces_e40_read_under_93=int(hard.sum()), mean_gain_of_consistency_on_those=float((tok["consistent"] - tok["e40"])[hard].mean()) if hard.any() else None,
                          mean_gain_of_both_on_those=float((tok["both"] - tok["e40"])[hard].mean()) if hard.any() else None)
    res["predictions"] = dict(median_at_least_98_and_35_within=bool(np.median(tok["both"]) >= 0.98 and (above["both"] <= 0.20).sum() >= 35),
                              consistency_gains_five_points_where_e40_was_worst=bool(hard.any() and (tok["consistent"] - tok["e40"])[hard].mean() >= 0.05),
                              handwriting_within_half_a_bit=bool(res["handwriting"]["minus_canonical"]["mean"] <= 0.50))
    res["decisions"] = dict(reader_gets_used_to_a_typeface=res["predictions"]["median_at_least_98_and_35_within"])
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=res["summary"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
