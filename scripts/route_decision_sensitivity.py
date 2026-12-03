"""How far the missed links of the workstation's learned subject router stand from being followed.

Reads the frozen per-predicate outputs references/evidence/subject_route/ink_events.jsonl.gz (the learned ink
router on 4,868 held predicates) and changes nothing. For a share `c` of true links that carry a label in
training (IlmTheory.Routes.corrected_beats_blank: compare a link's weight with the direct route's weight less
1 - c), it counts
  reach   missed links (the router chose direct, the right donor is its best link) whose link would win, and
  risk    an upper count of direct predicates answered right now whose direct route could lose (as if all the
          weight not on direct sat on one link).
A sensitivity reading of held outputs: no value of c is chosen here, and none may be chosen on these predicates.

    python3 scripts/route_decision_sensitivity.py
"""

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "references/evidence/subject_route/ink_events.jsonl.gz"
OUT = ROOT / "references/evidence/route_decisions/sensitivity.json"


def main():
    with gzip.open(SRC, "rt") as f:
        rows = [json.loads(line) for line in f]
    direct = lambda route: route[1] is None and route[2] is None
    shared = [r for r in rows if r["inherited"]]
    other = [r for r in rows if not r["inherited"]]
    missed = [r for r in shared if direct(r["route"])]
    best = [r for r in missed if r["donor_rank"] == 2]  # the right donor is the heaviest link
    gap = np.array([r["p_selected"] - r["p_gold"] for r in best])
    right_direct = np.array([r["p_selected"] for r in other if r["routed"] == r["gold"] and direct(r["route"])])
    res = dict(source=str(SRC.relative_to(ROOT)), predicates=len(rows), shared_subject=len(shared), missed_links=len(missed), missed_with_the_right_donor_as_best_link=len(best),
               gap_direct_minus_right_link=dict(quantiles={str(q): float(np.quantile(gap, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}, below_0_05=int((gap < 0.05).sum()), below_0_15=int((gap < 0.15).sum()), above_0_5=int((gap > 0.5).sum())),
               direct_predicates_right_through_the_direct_route=int(len(right_direct)),
               by_kept_share=[dict(kept_share=c, reach=int((gap < 1 - c).sum()), risk_upper=int(((1 - right_direct) > right_direct - (1 - c)).sum())) for c in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5)],
               note="a sensitivity reading of held outputs; the kept share has to be fixed on training or development predicates before any held predicate is scored with it")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
