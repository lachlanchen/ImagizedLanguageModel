# PTLM v3 and the efficiency tests: registered protocol

Registered 29 November 2026, after the [v2 result](ptlm_v2_result.md) and before any code for these comparisons was written. There are three separate comparisons. Each changes one thing relative to v2 and uses the v2 data, split, memory, schedule (894 updates, batch 32, AdamW 2×10⁻³, seed 20261129), held books and evaluator. All hardware is the same 4-core CPU.

## E1: exact visual induction in the base measure (PTLM v3)

* **Observed failure:** v2 wrote 14 of 216 referents but rebound 0 when the page was renamed.
* **Theory:** an equality-only predictor commutes with every renaming (`induction_equivariant`, `induction_rebinds`), and a fixed table cannot follow one (`table_cannot_follow_rename`).
* **Change:** add a page induction cache to the base:

  $$b=(1-\varepsilon-\gamma-\eta)q_0+\gamma\pi+\eta\,\iota+\varepsilon s.$$

  Here $\iota(y)$ is the continuation distribution after earlier exact matches (pixel identity) of the last $k\le3$ runs in the history, using the longest $k$ with a match. Matched contexts may include written runs; continuations must be source runs. The gate $\eta=\sigma(w^\top h+u_k+c)$ starts near 0.1 and is 0 when nothing matches.
* **Arms:** aware and blind, as in v2.
* **Endpoints:**
  * all v2 endpoints;
  * **referent edits: B3 both-correct pairs**, the theorem's prediction.
* **Success:** all v2 criteria, plus referent both-correct ≥ 10 % of pairs and above the blind twin.
* **Abandon induction** if referent both-correct stays at 0.

## E2: the lexicon as a table (token twin of v2)

* **Question:** do pixels save parameters at matched quality?
* **Change:** replace the pixel run encoder (letter CNN plus run encoder) with a learned embedding table, one row per vocabulary run plus one unknown row. Everything else is v2. Both arms are trained.
* **Endpoint:** all-target log-loss and exact match of the token twin against glyph v2, with parameter counts.
* **Pre-stated reading:** if glyph v2 is no worse (log-loss within 0.02 nats, or better), the measured parameter ratio at matched quality is reported. The lexical part of a token model grows as V·d, while the glyph encoder's parameters do not depend on V, so the ratio is extrapolated only as that formula with this V. If the token twin is better by more than 0.02 nats, there is no parameter advantage at matched quality.

## E3: compute at matched quality against a standard transformer

* **Baseline:** a standard causal token transformer with no count memory and no candidates. Width 128, 4 layers, 4 heads, input embedding table and exact adaptive softmax over the full vocabulary (cutoffs 2,000 and 20,000).
* **Training:** non-overlapping 224-run windows from M ∪ T (the same text v2 used), AdamW 10⁻³ with cosine decay over the budget, batch 32, 3 threads.
* **Budgets:** 1×, 4× and 16× v2's measured fitting time, 224 s (64 s memory build plus 160 s tilt), so 224 s, 896 s and 3,584 s of wall clock. Tokenisation is shared and excluded for both.
* **Evaluation:** the same 89,088 held targets, top-1 and exact log-loss, each predicted from its 224-run window.
* **Endpoint:** the smallest budget at which the transformer reaches v2 on all-target top-1 (22.27 %) or log-loss (4.870 nats).
  * If no budget reaches it, report "multiplier > 16× on this endpoint" and nothing larger.
  * If one does, report the bracketing budgets.
* **No claim of 1,000× is made from extrapolation.**

## Rules

There is no checkpoint selection, no change of criteria and no seed reruns unless every arm is rerun and reported. Any multiplier is stated only for the endpoint measured, together with its storage cost.
