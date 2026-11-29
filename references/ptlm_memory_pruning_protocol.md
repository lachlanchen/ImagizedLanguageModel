# E6: pruning the count memory, registered protocol

Registered 29 November 2026, before any code for this comparison was written and before any model was fitted.

## Observed failure

E3 measured a compute advantage of more than 16× for PTLM against a standard transformer at v2's quality. It is paid for in storage: 2.15 GB of counts against 71 MB of transformer weights ([result](ptlm_v3_efficiency_result.md)). The model uses only part of that file: the Kneser–Ney tables at orders 4, 3 and 2 and the unigram, 1.81 GB. The count-rule tables (346 MB) serve only the baseline.

Measured on the frozen memory:
* **order 4:** 90.6 % of the 28.7 M (context, run) pairs occur exactly once, and they carry 66.7 % of the order-4 count mass;
* **order 3:** 83.4 % of the continuation-count pairs are singletons.

## One bounded change

**A count cutoff with exact Kneser–Ney renormalisation**, applied to orders 4 and 3 only:
* Drop every pair with count 1.
* For each surviving context, keep its original total and give its back-off the pruned discount mass, so that the context distribution stays exactly normalised. The back-off weight becomes $(d\,\text{types}+(1-d)\,n_1)/\text{total}$ instead of $d\,\text{types}/\text{total}$, where $n_1$ is the number of pruned pairs.
* A context whose continuations were all singletons is removed. Its back-off weight would be exactly 1, so removing it changes nothing.

Order 2 and the unigram are unchanged. Index arrays (`total`, `types`, `by_count`, `start`) are stored as int32 in every table. The count-rule tables are copied unchanged, because they belong to the baseline, not to the model.

Everything else is v3, unchanged:
* data, split and held books;
* the 894-update schedule, seed and arms (aware and blind);
* the evaluator.

The new arm is called **v3p**.

## Endpoints

1. **Model memory bytes**: orders 4, 3 and 2 plus the unigram, against v3's 1.81 GB.
2. **Paired v3p − v3 differences** on the 89,088 held targets, with the 64-book bootstrap:
   * log-loss and exact top-1, overall;
   * the same on present and absent targets.
3. All v3 endpoints: page use, absent-conditioned evidence, κ, referent edits, LAMBADA, COPA and free writing.
4. The base alone (arm A) with the pruned memory.

## Decision

* **Matched quality:** the v3p − v3 all-target log-loss has upper bound ≤ 0.02 nats, and the all-target top-1 has lower bound ≥ −0.3 points. If so, report the storage ratio at matched quality, and the E3 storage comparison with the pruned bytes.
* **Otherwise,** report the measured trade between storage and quality, and no storage multiplier.

There is no other cutoff, no checkpoint selection and no seed rerun unless every arm is rerun and reported.
