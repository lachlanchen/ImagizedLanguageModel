"""Registered decisions for E1-E3 of references/ptlm_v3_efficiency_protocol.md.

Reads only frozen evidence (per-target arrays of v2, v3 and the token twin, and
the three transformer budgets) and writes
references/evidence/ptlm_efficiency/summary.json. Paired differences use the
same 64-book bootstrap as the evaluator (2,000 resamples, seed 7).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "references/evidence"
BOOT = 2000


def boot_mean(values, books, mask=None, reps=BOOT, seed=7):
    mask = np.ones(len(values), bool) if mask is None else mask
    v, bk = values[mask].astype(np.float64), books[mask]
    ub, inv = np.unique(bk, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(ub))
    cnts = np.bincount(inv, minlength=len(ub)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ub), size=(reps, len(ub)))
    stats = sums[draws].sum(1) / np.maximum(cnts[draws].sum(1), 1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return dict(mean=float(v.mean()) if len(v) else math.nan, lo=float(lo), hi=float(hi), n=int(mask.sum()))


def main(out_path):
    books = np.repeat(np.load(ROOT / "data/ptlm/examples_H.npz")["book"], 29)
    tf = {v: dict(np.load(EV / f"ptlm_{v}/teacher_forced.npz")) for v in ("v2", "v3", "v2tok")}
    res = {v: json.loads((EV / f"ptlm_{v}/results.json").read_text()) for v in ("v2", "v3", "v2tok")}
    for v in tf:
        assert (tf[v]["target"] == tf["v2"]["target"]).all()
    target = tf["v2"]["target"].reshape(-1)
    present = tf["v2"]["present"].reshape(-1)

    def ll(v):
        return -tf[v]["lq_B"].reshape(-1)

    def ok(v):
        return (tf[v]["pred_B"].reshape(-1) == target).astype(np.float64)

    def paired(a, b):
        """a minus b, book bootstrap, all / absent / present."""
        return {
            "logloss": {k: boot_mean(ll(a) - ll(b), books, m) for k, m in (("all", None), ("absent", ~present), ("present", present))},
            "exact": {k: boot_mean(ok(a) - ok(b), books, m) for k, m in (("all", None), ("absent", ~present), ("present", present))},
        }

    v2_rule_abs = res["v2"]["exact"]["rule"]["absent"]["mean"]
    rv3 = res["v3"]
    e1 = dict(
        v3_minus_v2=paired("v3", "v2"),
        criteria={
            "1_page_use_lower_gt_0.02": rv3["page_use_all_C_minus_B"],
            "2_absent_conditioned_lower_gt_0": rv3["absent_conditioned_C_minus_B"],
            "3a_all_exact_ge_rule": [rv3["exact"]["B"]["all"]["mean"], rv3["exact"]["rule"]["all"]["mean"]],
            "3b_absent_exact_ge_rule": [rv3["exact"]["B"]["absent"]["mean"], v2_rule_abs],
            "4_kappa_gt_1": rv3["coherence_teacher_forced"]["B"]["kappa"],
            "referent_both_correct_B_C_pairs": [rv3["referent_edits"]["B"]["both_correct"],
                                                rv3["referent_edits"]["C"]["both_correct"],
                                                rv3["referent_edits"]["pairs"]],
        },
    )
    c = e1["criteria"]
    e1["passes"] = {
        "1": c["1_page_use_lower_gt_0.02"]["lo"] > 0.02,
        "2": c["2_absent_conditioned_lower_gt_0"]["lo"] > 0,
        "3a": c["3a_all_exact_ge_rule"][0] >= c["3a_all_exact_ge_rule"][1],
        "3b": c["3b_absent_exact_ge_rule"][0] >= c["3b_absent_exact_ge_rule"][1],
        "4": c["4_kappa_gt_1"] > 1,
        "referent_10pct": c["referent_both_correct_B_C_pairs"][0] >= 0.10 * c["referent_both_correct_B_C_pairs"][2],
        "referent_above_blind": c["referent_both_correct_B_C_pairs"][0] > c["referent_both_correct_B_C_pairs"][1],
    }
    e1["success"] = all(e1["passes"].values())
    e1["abandon_induction"] = c["referent_both_correct_B_C_pairs"][0] == 0

    e2_gap = paired("v2tok", "v2")
    glyph_ll, tok_ll = res["v2"]["logloss_B"]["all"]["mean"], res["v2tok"]["logloss_B"]["all"]["mean"]
    e2 = dict(
        token_minus_glyph=e2_gap,
        logloss=dict(glyph=glyph_ll, token=tok_ll),
        parameters=dict(glyph=res["v2"]["parameters"], token=res["v2tok"]["parameters"]),
        lambada=dict(glyph=res["v2"]["lambada_test"]["B"]["correct"], token=res["v2tok"]["lambada_test"]["B"]["correct"]),
        referent_both_correct=dict(glyph=res["v2"]["referent_edits"]["B"]["both_correct"],
                                   token=res["v2tok"]["referent_edits"]["B"]["both_correct"]),
        glyph_no_worse=bool(glyph_ll <= tok_ll + 0.02),
    )
    e2["whole_model_parameter_ratio"] = e2["parameters"]["token"] / e2["parameters"]["glyph"]

    budgets = []
    for b in (224, 896, 3584):
        r = json.loads((EV / f"ptlm_efficiency/transformer_{b}s.json").read_text())
        budgets.append(dict(budget_seconds=b, multiple=b // 224, steps=r["steps"], tokens=r["tokens"],
                            parameters=r["parameters"], train_flops_estimate=r["train_flops_estimate"],
                            exact_all=r["exact"]["rate_all"],
                            exact_absent=r["exact"]["absent"] / int((~present).sum()),
                            exact_present=r["exact"]["present"] / int(present.sum()),
                            logloss=r["logloss"]))
    v2_exact, v2_ll = res["v2"]["exact"]["B"]["all"]["mean"], glyph_ll
    reached = [b["multiple"] for b in budgets if b["exact_all"] >= v2_exact or b["logloss"]["all"] <= v2_ll]
    e3 = dict(
        target=dict(exact_all=v2_exact, logloss_all=v2_ll,
                    exact_absent=res["v2"]["exact"]["B"]["absent"]["mean"],
                    exact_present=res["v2"]["exact"]["B"]["present"]["mean"],
                    logloss_absent=res["v2"]["logloss_B"]["absent"]["mean"],
                    logloss_present=res["v2"]["logloss_B"]["present"]["mean"]),
        ptlm_v2_fit_seconds=224, ptlm_v2_memory_bytes=res["v2"]["memory_bytes"],
        ptlm_v2_parameters=res["v2"]["parameters"],
        transformer_bytes_fp32=budgets[0]["parameters"] * 4,
        budgets=budgets,
        smallest_multiple_reaching_v2=min(reached) if reached else None,
        verdict=("multiplier > 16x on this endpoint" if not reached else f"reached at {min(reached)}x"),
    )
    out = dict(E1=e1, E2=e2, E3=e3)
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(E1_passes=e1["passes"], E1_success=e1["success"], E2_gap=e2_gap["logloss"]["all"],
                          E2_exact=e2_gap["exact"]["all"], E2_ratio=e2["whole_model_parameter_ratio"],
                          E1_ll=e1["v3_minus_v2"]["logloss"]["all"], E1_exact=e1["v3_minus_v2"]["exact"]["all"],
                          E3=e3["verdict"]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else EV / "ptlm_efficiency/summary.json")
