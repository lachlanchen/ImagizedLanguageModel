"""Registered decisions for the memory experiments, from frozen arrays:
E6 (v3p vs v3), E9 (v3m vs v3p), E10 (v3x vs v3p) and E7 (v4 vs v3), as paired
differences with the 64-book bootstrap.
Usage: python3 scripts/summarize_e6.py NEW BASELINE   (default v3p v3)
Writes references/evidence/ptlm_NEW/summary.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_ptlm_efficiency import boot_mean  # noqa: E402

EV = ROOT / "references/evidence"


def main(new="v3p", base="v3"):
    books = np.repeat(np.load(ROOT / "data/ptlm/examples_H.npz")["book"], 29)
    a = dict(np.load(EV / f"ptlm_{new}/teacher_forced.npz"))
    b = dict(np.load(EV / f"ptlm_{base}/teacher_forced.npz"))
    assert (a["target"] == b["target"]).all()
    y = a["target"].reshape(-1)
    pres = b["present"].reshape(-1)
    out = {}
    for arm in ("A", "B", "C"):
        dl = (-a[f"lq_{arm}"].reshape(-1)) - (-b[f"lq_{arm}"].reshape(-1))
        dk = (a[f"pred_{arm}"].reshape(-1) == y).astype(float) - (b[f"pred_{arm}"].reshape(-1) == y).astype(float)
        out[arm] = {k: dict(logloss=boot_mean(dl, books, m), exact=boot_mean(dk, books, m))
                    for k, m in (("all", None), ("absent", ~pres), ("present", pres))}
    mp = EV / f"ptlm_{new}/memory.json"
    mem = json.loads(mp.read_text()) if mp.exists() else None
    rp, r3 = (json.loads((EV / f"ptlm_{v}/results.json").read_text()) for v in (new, base))
    B = out["B"]["all"]
    matched = B["logloss"]["hi"] <= 0.02 and B["exact"]["lo"] >= -0.003
    res = dict(new=new, baseline=base, paired=out, memory=mem, matched_quality=bool(matched),
               storage_ratio_at_matched_quality=(mem or {}).get("ratio") if matched else None,
               adopt_rule=dict(logloss_upper_below_0=B["logloss"]["hi"] < 0, exact_lower_above_0=B["exact"]["lo"] > 0),
               new_scores=dict(logloss=rp["logloss_B"]["all"]["mean"], exact=rp["exact"]["B"]["all"]["mean"],
                        exact_absent=rp["exact"]["B"]["absent"]["mean"],
                        page_use=rp["page_use_all_C_minus_B"], absent_conditioned=rp["absent_conditioned_C_minus_B"],
                        kappa=rp["coherence_teacher_forced"]["B"]["kappa"], lambada=rp["lambada_test"]["B"]["correct"],
                        referent=rp["referent_edits"]["B"]["both_correct"], copa=rp["balanced_copa"]["B"]["items_correct"]),
               baseline_scores=dict(logloss=r3["logloss_B"]["all"]["mean"], exact=r3["exact"]["B"]["all"]["mean"],
                       exact_absent=r3["exact"]["B"]["absent"]["mean"], lambada=r3["lambada_test"]["B"]["correct"],
                       referent=r3["referent_edits"]["B"]["both_correct"]),
               count_rule=dict(exact=rp["exact"]["rule"]["all"]["mean"], exact_absent=rp["exact"]["rule"]["absent"]["mean"]))
    (EV / f"ptlm_{new}/summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "paired"}, indent=1))
    for arm in ("A", "B"):
        for k, v in out[arm].items():
            print(arm, k, "dlogloss %+.4f [%+.4f, %+.4f]" % (v["logloss"]["mean"], v["logloss"]["lo"], v["logloss"]["hi"]),
                  "dexact %+.4f [%+.4f, %+.4f]" % (v["exact"]["mean"], v["exact"]["lo"], v["exact"]["hi"]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
