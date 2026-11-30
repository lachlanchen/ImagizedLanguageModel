# E43 and E44 results: two checks on getting used to a page

Protocols: [eye_selfcheck_protocol.md](eye_selfcheck_protocol.md) and [eye_selfcheck2_protocol.md](eye_selfcheck2_protocol.md), each registered before its code. Evidence: `references/evidence/e43_eye_selfcheck/result.json`, `references/evidence/e44_eye_selfcheck2/result.json`. Both tests wrap the rule of [E42](eye_consistency_result.md) (ratios to the training frequency), which made six of 47 faces worse, in a check that accepts a round only if the page's own evidence total rises. Both were overtaken by [E45](eye_page_rate_result.md), which repaired the rule itself and needed no check; they were run to completion to record their outcomes.

## E43: shape counted at every occurrence

**All three predictions hold and the decision holds, but the check is so strict that it gives up most of the gain.**

| Share of tokens read (median) | First reading | E42's rule | With the check |
|---|---|---|---|
| 11 fresh faces | 95.7% | 97.9% | 97.7% |
| 47 earlier faces | 94.1% | 96.4% | 94.2% |

* **Prediction 1** (no face more than a point worse than its first reading): **holds**; none of 58.
* **Prediction 2** (fresh median up by at least a point): **holds**, 2.0 points.
* **Prediction 3** (the three collapses of E42 do not happen): **holds**.
* **Decision. Safe: yes.** But on the 47 earlier faces the check keeps a round on only 12, and the median returns to within 0.1 point of the first reading: E42's rule gained 2.3 points there, the checked rule 0.1.

## E44: shape counted once per form

**The decision fails. The looser check keeps the gain and lets the harm back in.**

| 58 faces | First reading | E42's rule | With the check |
|---|---|---|---|
| Median share of tokens read | 94.2% | 96.8% | 96.8% |
| Faces at 97% or more | 14 | 27 | 26 |
| Faces within 0.20 bits | 17 | 32 | 31 |

* **Prediction 1** (no face more than a point worse): **fails**; 7 faces.
* **Prediction 2** (keeps three quarters of the gain where E42 gained): **holds**; 98% of it on 40 faces.
* **Prediction 3** (the three collapsed faces within a point of their first reading): **fails**.
* **Decision. Safe: no.**

## What the pair shows

A check on the evidence total cannot do both jobs with this rule. Counted strictly it refuses nearly every round; counted as the rule itself counts, it approves the rounds that do harm, because the harm comes from the evidence being wrong (the base rate), not from too little of it. The repair was to the evidence: E45 takes the base rate from the page, after which 57 of 58 faces improve with no check. A check returns in [E49](page_decides_protocol.md) in a different role: there the test is whether the page as read has become more probable, and it guards a rule that may choose any sign.
