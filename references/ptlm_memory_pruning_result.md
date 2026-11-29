# E6: pruning the count memory (result)

**Removing every n-gram seen only once at orders 4 and 3 shrinks the model's memory 7.3×, from 1.81 GB to 246 MB. Quality is matched by the registered rule: log-loss is unchanged and top-1 is higher.** Pruning even improves the bare memory, which shows that the single discount d = 0.75 over-trusts singletons. Two secondary measures get worse: teacher-forced coherence κ drops below 1, and free writing repeats more.

[Protocol, registered before any code](ptlm_memory_pruning_protocol.md) · [Decision](evidence/ptlm_v3p/summary.json) · [All endpoints](evidence/ptlm_v3p/results.json) · [Memory receipt](evidence/ptlm_v3p/memory.json) · [Original output pixels](evidence/ptlm_v3p/outputs.zip) · weights [`models/ptlm_v3p`](../models/ptlm_v3p/)

The theorem behind the construction is `cutoff_normalised` with `cutoff_tv` (`Memory.lean`). The pruned memory is an exact distribution in every context, and it moves at most $2(1-d)|P|/N$ of total variation per context. A unit test checks the normalisation on real tables.

## What changed

| Table | Pairs before | Pairs after | Contexts before | Contexts after |
|---|---:|---:|---:|---:|
| order 4 | 28,736,740 | 2,699,503 | 16,818,015 | 1,148,181 |
| order 3 | 16,818,304 | 2,790,158 | 4,581,925 | 584,468 |
| order 2 | 4,582,020 | unchanged | 96,745 | unchanged |
| **model memory bytes** | **1,806,152,892** | **245,908,272** (7.34× smaller) | | |

Everything else is v3: data, held books, the 894 updates, seed, arms and evaluator. The count-rule tables are baseline-only and were carried over unchanged.

## Registered decision

Paired v3p − v3 on 89,088 held targets (64-book bootstrap):

| | Log-loss (nats) | Exact top-1 (points) |
|---|---:|---:|
| **all targets** | **−0.0002 [−0.0039, +0.0035]** | **+0.43 [+0.30, +0.56]** |
| absent from history | −0.026 [−0.032, −0.019] | +0.14 [+0.03, +0.26] |
| in history | +0.023 [+0.020, +0.027] | +0.69 [+0.48, +0.91] |
| bare memory (arm A), all | −0.021 [−0.025, −0.016] | +0.51 [+0.40, +0.63] |

The rule required a log-loss upper bound ≤ 0.02 and a top-1 lower bound ≥ −0.3 points. Both hold, so **quality is matched, and the storage ratio is 7.3×.**

## All endpoints

| | v3 | v3p |
|---|---:|---:|
| Exact, all | 22.45 % | **22.88 %** |
| Exact, absent (count rule 9.43 %) | 8.94 % | 9.08 % |
| Log-loss | 4.849 | 4.849 |
| Page use, all targets | +0.295 [0.249, 0.345] | +0.293 [0.248, 0.344] |
| Absent-conditioned evidence | +0.030 [0.027, 0.033] | +0.033 [0.031, 0.035] |
| Teacher-forced κ | 1.007 | **0.986** |
| LAMBADA test exact (5,153) | 401 | **438** |
| Referent both-correct (216) | 8 | 8 |
| Referent originals correct | 25 | 16 |
| Balanced COPA items (1,000) | 499 | 509 |
| Free writing, repeated trigrams | 0.114 | **0.152** |

## Reading

* **Why pruning helps.** With one discount of 0.75, a context seen once gives its single continuation at least 25 % of the mass. On held books those continuations rarely recur, so returning that mass to the back-off improves both log-loss and top-1 of the bare memory. The registered next step, E9, estimates separate discounts from the count-of-counts instead of using the all-or-nothing cutoff.
* **What the trained model does with it.** Log-loss is unchanged overall. It moves from words in the history (+0.023 nats) to new words (−0.026 nats), which goes in the direction of the absent-word deficit. Top-1 rises in both groups.
* **What got worse.**
  * κ falls below 1, so v3's criterion 4 (κ > 1) would now fail.
  * Free writing repeats more trigrams (0.152 against 0.114).
  * Fewer original referents are recovered (16 against 25), although both-correct rebinding is unchanged at 8.

  These are reported as measured. The registered decision for E6 concerns storage at matched log-loss and top-1 only.
* **Compute against storage (E3).** The model's memory is now 246 MB against the transformer's 71 MB of fp32 weights, a 3.5× storage ratio, down from 25×. The compute advantage measured in E3 (> 16× at v2's quality) still holds at this quality, because v3p is at least as good as v2.

## Run note

The evaluation ran under CPU contention with the E4 Chinese training, taking 5,096 s against 423 s alone. Nothing in this experiment is wall-clock budgeted.
