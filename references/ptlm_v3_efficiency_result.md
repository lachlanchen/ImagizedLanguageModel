# PTLM v3 and the efficiency tests (result)

**Summary.**
* **Induction (E1).** Exact visual induction made the first referent rebindings, 8 of 216 pairs (blind twin 0). It also gave the best log-loss so far and lifted LAMBADA from 70 to 401 of 5,153. It misses its registered 10 % bar and the absent-word top-1 rule.
* **Lexicon (E2).** Replacing the pixel lexicon with an embedding table makes the model **31.9× larger and worse**.
* **Compute (E3).** A standard transformer given **16× v2's CPU fitting time** still does not reach v2's quality, so the compute multiplier at this endpoint is **above 16×**. v2 pays for this with 2.15 GB of stored counts, against 71 MB of transformer weights.

All three comparisons were registered before any code for them was written ([protocol](ptlm_v3_efficiency_protocol.md)). Each changes one thing relative to [v2](ptlm_v2_result.md) and keeps its data, split, memory, schedule (894 updates), seed, 64 held books (89,088 targets) and evaluator. Hardware: the same 4-core CPU, no GPU.

Evidence:
* [Registered decisions](evidence/ptlm_efficiency/summary.json), recomputed from frozen arrays by [`scripts/summarize_ptlm_efficiency.py`](../scripts/summarize_ptlm_efficiency.py)
* [v3 endpoints](evidence/ptlm_v3/results.json) · [v3 original output pixels](evidence/ptlm_v3/outputs.zip)
* [Token-twin endpoints](evidence/ptlm_v2tok/results.json) · [token-twin pixels](evidence/ptlm_v2tok/outputs.zip)
* [Transformer budgets](evidence/ptlm_efficiency/) (results and training logs)
* Weights: [`models/ptlm_v3`](../models/ptlm_v3/) and [`models/ptlm_v2tok`](../models/ptlm_v2tok/)

Intervals are 95 % book-bootstrap intervals over the 64 held books (2,000 resamples). Differences are paired by target.

## E1: exact visual induction in the base measure

**Change.** The base adds a page induction cache, $b=(1-\varepsilon-\gamma-\eta)q_0+\gamma\pi+\eta\,\iota+\varepsilon s$. Here $\iota$ follows the earlier exact pixel matches of the last $k\le3$ runs; matched contexts may include written runs, continuations must be source runs. The gate is learned and is zero when nothing matches. The model has 369,595 parameters (v2: 369,494).

| Registered criterion | v3 | Result |
|---|---|---|
| 1. Page use, all targets (blind − aware), lower bound > 0.02 nats | **+0.295** [0.249, 0.345] | passes |
| 2. Absent-conditioned page evidence, lower bound > 0 | **+0.030** [0.027, 0.033] | passes |
| 3a. All-target exact ≥ count rule | 22.45 % vs 19.45 % | passes |
| 3b. Absent-target exact ≥ count rule | 8.94 % vs 9.43 % | **fails** |
| 4. Teacher-forced κ > 1 | 1.007 | passes (barely) |
| Referent edits: both-correct > blind twin | 8 vs 0 | passes |
| Referent edits: both-correct ≥ 10 % of 216 | 8 (3.7 %) | **fails** |
| Abandon induction if both-correct = 0 | 8 | not triggered |

**Registered decision: not a success; induction is kept.**

Against v2, paired on the same targets:
* **log-loss:** −0.021 nats [−0.025, −0.017], better. The gain is on words already in the history (−0.044 [−0.052, −0.036]). Absent words cost slightly more (+0.003 [0.002, 0.004]), the price of the mass the cache moves onto copies.
* **exact:** +0.19 points [0.08, 0.30], better.

LAMBADA test exact final words rose from 70 to **401** of 5,153. All 401 are words present in the passage; the blind twin gets 62. Balanced COPA stays at chance (499 of 1,000).

**What the theory predicted, and where it stops.** `induction_rebinds` says that the equality-only cache follows a renaming exactly. The 8 rebindings came from that route, and every arm without the cache stayed at 0. But the cache is only one component of the mixture, and the count memory $q_0$ and the learned correction are not equivariant under renaming. The bottleneck is visible in the counts:
* only 25 of 216 original referents are predicted at all;
* 8 of those 25 rebind.

The failure is therefore mostly recall of the referent at the right position, not loss of the binding once found. *Candidate next change (not run):* make every page-dependent feature of the correction equality-only, so the whole correction commutes with renaming, and test whether both-correct reaches 10 %.

## E2: the lexicon as a table (token twin of v2)

**Change.** The pixel run encoder (letter CNN and run encoder) is replaced by one learned embedding row per vocabulary run (119,507) plus an unknown row. Everything else is v2.

| | Glyph v2 | Token twin |
|---|---:|---:|
| Parameters, whole model | **369,494** | 11,775,958 |
| Parameters, lexicon | **66,208** | 11,472,672 |
| Log-loss, all targets (nats) | **4.870** | 4.903 |
| Exact next run, all | **22.27 %** | 22.05 % |
| LAMBADA test exact (5,153) | **70** | 47 |
| Referent both-correct (216) | 0 | 1 |

Paired token − glyph:
* **log-loss:** +0.033 nats [0.029, 0.037], worse. Most of the loss is on words in the history (+0.059 [0.051, 0.067]).
* **exact:** −0.22 points [−0.34, −0.11], worse.

**Registered decision.** The glyph model is no worse; it is better by more than the 0.02-nat margin. The measured parameter ratio at matched quality is therefore reported:
* **31.9×** for the whole model;
* **173×** for the lexicon.

The token lexicon grows as V·d. With d = 96 and the glyph encoder fixed, the lexical ratio reaches 1,000× at V ≈ 690,000 types. That is the formula at this V, not a measured quality claim at that V. The token twin's one referent rebinding is reported as observed.

## E3: compute at matched quality against a standard transformer

**Baseline.** A standard causal token transformer:
* no count memory and no candidates;
* width 128, 4 layers, 4 heads;
* input embedding and an exact adaptive softmax over all 119,507 runs;
* **17,752,208 parameters** (15,296,768 of them in the embedding).

It trained on non-overlapping 224-run windows of the same M ∪ T books with AdamW 10⁻³, cosine decay over the budget, batch 32 and 3 threads. It was scored on the same 89,088 targets, each predicted from its own 224-run window. v2's fitting time is 224 s: 64 s to build the count memory and 160 s to fit.

| Budget | Wall clock | Updates | Tokens seen | Train FLOPs (est.) | Exact, all | Exact, absent | Exact, in history | Log-loss (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1× | 224 s | 365 | 2.6 M | 4.2×10¹³ | 9.76 % | 1.56 % | 17.30 % | 6.352 |
| 4× | 896 s | 1,405 | 10.0 M | 1.6×10¹⁴ | 12.91 % | 2.47 % | 22.50 % | 5.873 |
| 16× | 3,584 s | 5,245 | 37.4 M | 6.1×10¹⁴ | 17.09 % | 5.06 % | 28.13 % | 5.361 |
| **PTLM v2 (target)** | 224 s | 894 | — | — | **22.27 %** [21.66, 22.89] | 8.95 % | 34.50 % | **4.870** [4.765, 4.976] |

**Registered endpoint:** the smallest budget that reaches v2 on all-target top-1 (22.27 %) or log-loss (4.870 nats). No budget does. **Compute multiplier > 16× on this endpoint**, and the protocol forbids stating anything larger.

Reading the table:
* **Margin.** At 16×, the transformer is 5.2 points and 0.49 nats short of v2. That is about eight times the half-width of v2's interval. The transformer's per-target scores were not saved, so this gap has no paired interval.
* **Trend.** The curve has not flattened: log-loss falls about 0.5 nats per 4× of compute. The true multiplier at this endpoint is unknown beyond 16×, and nothing here licenses extrapolating it to 1,000×.
* **Where the gap is.** It is widest on words absent from the history (5.06 % vs 8.95 % for v2 and 9.43 % for the count rule). That is the rote collocation tail, which the count memory stores in one pass and gradient descent must learn exposure by exposure. This is the direction hypothesis H1′ predicts ([efficiency theory, source 2](ilm_efficiency_theory.md#source-2-storage-versus-computation-training-compute)).
* **Storage.** The compute advantage is bought with storage: v2's count memory is **2.15 GB**, against **71 MB** of fp32 transformer weights. That is a 30× storage ratio in the opposite direction. E3 measures a trade of compute for stored bytes, not a free saving.

**Limits of this comparison:**
* one fixed transformer configuration, with no hyperparameter search (registered, so neither side was tuned);
* CPU wall clock, with 3 threads on both sides; the ratio on a GPU was not measured and may differ;
* one seed;
* inference compute was not measured.

## Verdict on the three efficiency sources

| Cost type | Measured at Q = v2 quality | Status |
|---|---|---|
| Whole-model parameters | 31.9× fewer, quality better | measured (E2) |
| Lexical parameters | 173× fewer; 1,000× at V ≈ 690k by formula | measured at V = 119,507 (E2) |
| Training compute (CPU wall clock) | > 16×, paid for with 30× more stored bytes | lower bound (E3) |
| Information on clean print | none possible | theorem (`injective_no_excess`) |

None of these is a meaning result. Referent rebinding (8 of 216) is the first behaviour that changes correctly when the page is renamed, but it is below its registered bar, and Balanced COPA is at chance in every arm.
