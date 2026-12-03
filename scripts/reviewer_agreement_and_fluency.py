"""Do the two reviewers' verdicts on meaning follow how well an answer reads?

Reads the workstation's frozen panel of 55 answers (references/evidence/finite_subject_writer: reader_A.json,
reader_B.json; each answer has a verdict on grammar and one on meaning from each of two model reviewers) and writes
references/evidence/exchange_twins/reviewers.json:

  agreement of the two reviewers on each verdict (which, by IlmTheory.Exchange.agreement_does_not_identify, says
  nothing about whether the verdicts are right);
  for each reviewer, the share of answers judged to preserve the meaning among those judged grammatical and among
  those judged not, their difference, and the two-sided chance of a difference at least as large when the meaning
  verdicts are dealt to the answers at random (20,000 deals, seed 0).

A judge that accepted meaning because an answer reads well would show a positive difference. This is a check on one
panel with no twins in it; the measurement the theorems call for (the same answer beside its own source and beside an
exchanged twin) has not been made.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "references/evidence/finite_subject_writer"
OUT = ROOT / "references/evidence/exchange_twins/reviewers.json"


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists")
    readers = {k: {r["id"]: r for r in json.loads((SRC / f"reader_{k}.json").read_text())} for k in "AB"}
    ids = sorted(readers["A"])
    assert set(ids) == set(readers["B"])
    rng = np.random.default_rng(0)
    result = dict(what=__doc__.split("\n")[0], answers=len(ids), agreement={}, reviewers={})
    for k in ("grammar", "meaning"):
        a = np.array([readers["A"][i][k] for i in ids])
        b = np.array([readers["B"][i][k] for i in ids])
        result["agreement"][k] = dict(both_yes=int((a & b).sum()), both_no=int((~a & ~b).sum()), differ=int((a != b).sum()), share=float((a == b).mean()))
    for name, R in readers.items():
        g = np.array([R[i]["grammar"] for i in ids])
        m = np.array([R[i]["meaning"] for i in ids])
        diff = lambda mm: mm[g].mean() - mm[~g].mean()
        d = float(diff(m))
        deals = np.array([diff(rng.permutation(m)) for _ in range(20000)])
        result["reviewers"][name] = dict(
            grammatical=int(g.sum()), not_grammatical=int((~g).sum()),
            meaning_kept_among_grammatical=float(m[g].mean()), meaning_kept_among_not_grammatical=float(m[~g].mean()),
            difference=d, chance_of_a_difference_this_large=float((np.abs(deals) >= abs(d) - 1e-12).mean()),
            random_deal_interval_95=[float(np.quantile(deals, 0.025)), float(np.quantile(deals, 0.975))])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
