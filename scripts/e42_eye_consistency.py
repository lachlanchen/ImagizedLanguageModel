"""E42 (references/eye_consistency_protocol.md): page consistency with the prior
counted once. For every form on a page, each of its occurrences adds the ratio of
a candidate's probability in that context to its base rate; the base rate and the
shape enter once. Scored on the 47 faces and pages of E40.

Writes references/evidence/e42_eye_consistency/result.json; saved face by face.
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
import e30_font_independent_layer as e30  # noqa: E402
import e33_one_layer as e33  # noqa: E402
import e35_font_coverage as e35  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID, E40 = ROOT / "references/evidence/e42_eye_consistency", ROOT / "references/evidence/e40_eye_pose"
WINDOWS, CTX, ROUNDS = 512, e14.CTX, 3


def pooled(base, truth, inst, cand, shape, log_prior, first, rounds=ROUNDS):
    """Every form gets the candidate with the most evidence: its shape and base rate
    once, and at each occurrence log p(candidate | context) - log P(candidate)."""
    hist = first.copy()
    Wi = e14.windows(inst)
    prior = log_prior[cand]
    for _ in range(rounds):
        Wh = e14.windows(hist)
        acc = np.zeros(cand.shape, np.float64)
        for j in range(1, CTX + 1):
            m = np.flatnonzero(Wi[:, j] >= 0)
            if not len(m):
                continue
            ii = Wi[m, j]
            P = e19.dense_at(base, Wh[m], j)
            np.add.at(acc, ii, np.log(np.maximum(P[np.arange(len(m))[:, None], cand[ii]], 1e-30)) - prior[ii])
        choice = cand[np.arange(len(cand)), (shape + prior + acc).argmax(1)]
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
    eye = Eye(**e40["design"])
    known = eye.look(canonical)
    train_stream, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test"))
    counts = np.bincount(train_stream, minlength=n).astype(np.float64)
    log_prior = np.log((counts + 1) / (counts.sum() + n))
    short = test[: WINDOWS * CTX + 1]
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

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/eye_consistency_protocol.md", design=e40["design"], rounds=ROUNDS, context_windows=WINDOWS, faces={})
    more_cells, more_has = e35.render_more(omega, canonical)
    for name in more_cells:
        if name in res["faces"]:
            continue
        t0 = time.time()
        ids = np.flatnonzero(more_has[name])
        row_of = -np.ones(n, np.int64)
        row_of[ids] = np.arange(len(ids))
        inst = row_of[short].copy()
        inst[0] = -1
        beta = e40["faces"][name]["readers"]["eye_with_context"]["beta"]
        cand, sim = nearest(eye.look(more_cells[name][ids]), known, match=eye.match)
        plain = e33.read_tokens(base, short, inst, cand, sim, beta)  # the E40 reading
        forms_on_page = np.unique(inst[inst >= 0])
        row = dict(e40=scored(plain, inst), pooled=scored(pooled(base, short, inst, cand, (beta / e33.TAU) * sim.astype(np.float64), log_prior, plain), inst),
                   forms_on_page=int(len(forms_on_page)), tokens_shown=int((inst >= 0).sum()), beta=beta, seconds=round(time.time() - t0))
        assert abs(row["e40"]["tokens_recognised"] - e40["faces"][name]["readers"]["eye_with_context"]["tokens_recognised"]) < 1e-9
        res["faces"][name] = row
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: (dict(tokens=round(v["tokens_recognised"], 4), above=round(v["minus_canonical"]["mean"], 3)) if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    Fa = res["faces"]
    a = np.array([v["e40"]["tokens_recognised"] for v in Fa.values()])
    b = np.array([v["pooled"]["tokens_recognised"] for v in Fa.values()])
    above = np.array([v["pooled"]["minus_canonical"]["mean"] for v in Fa.values()])
    hard = a < 0.93
    res["summary"] = dict(faces=len(Fa), median_tokens=dict(e40=float(np.median(a)), pooled=float(np.median(b))), faces_read_worse_by_more_than_a_point=int((b < a - 0.01).sum()),
                          faces_read_better=int((b > a).sum()), faces_e40_read_under_93=int(hard.sum()), mean_gain_on_those=float((b - a)[hard].mean()) if hard.any() else None,
                          faces_within_0p20_bits=int((above <= 0.20).sum()), faces_at_97_or_more=int((b >= 0.97).sum()), faces_at_90_or_more=int((b >= 0.90).sum()))
    res["predictions"] = dict(no_face_worse_by_more_than_a_point=bool((b >= a - 0.01).all()), five_points_where_e40_was_worst=bool(hard.any() and (b - a)[hard].mean() >= 0.05),
                              median_at_least_96=bool(np.median(b) >= 0.96))
    res["decisions"] = dict(reader_gets_used_to_a_typeface=bool(res["predictions"]["no_face_worse_by_more_than_a_point"] and res["predictions"]["five_points_where_e40_was_worst"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=res["summary"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
