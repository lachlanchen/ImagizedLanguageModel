# E7: a gate that sees how surprising the page is (result)

**Giving the copy gate three features of the page did not improve the reader. Its ability to tell present from absent targets rose slightly (AUC 0.556 to 0.572), and no score changed beyond its interval. The registered success criterion is not met.**

[Protocol, registered before any fitting](ptlm_v4_gate_protocol.md) · evidence: [`summary.json`](evidence/ptlm_v4/summary.json), [`results.json`](evidence/ptlm_v4/results.json), [`gate_auc.json`](evidence/ptlm_v4/gate_auc.json) · code: [`ilm/visual_lm/ptlm_v4.py`](../ilm/visual_lm/ptlm_v4.py)

| Measure (pixel-aware arm, held books) | v3 | v4 | v4 − v3 |
|---|---:|---:|---|
| Log-loss, all targets (nats) | 4.8488 | 4.8484 | −0.0004 [−0.0018, +0.0010] |
| Log-loss, absent targets | | | −0.0012 [−0.0020, −0.0002] |
| Exact top-1, all targets | 22.45 % | 22.49 % | +0.03 pts [−0.05, +0.11] |
| Exact top-1, absent targets | 8.94 % | 8.98 % | +0.04 pts [−0.03, +0.11] |
| Gate AUC, present against absent | 0.556 | 0.572 | |
| LAMBADA final words (of 5,153) | 401 | 429 | |

* **Success: no.** Absent-target top-1 (8.98 %) stays below the count rule's 9.43 %.
* **Abandon: no.** The rule required both the AUC and absent-target top-1 to fail to rise; both rose, by amounts too small to matter.
* The gate still cannot tell whether the next word is on the page. The three features (the base probability of the page, the expected lift, a match flag) carry little of that information, which agrees with the gradient diagnosis of v3: the push to open and the push to close nearly cancel.
