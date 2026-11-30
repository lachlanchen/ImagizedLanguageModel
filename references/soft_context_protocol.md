# E28: can a count memory generalise across contexts of similar meaning? (registered protocol)

Registered 30 November 2026, before any code for this test was written. E26's first learning-curve points had been seen; they concern a different model (classes on the predicted side).

## Observed limit

The count memory matches contexts exactly. A context it has not seen tells it nothing, and its learning curve has exponent 0.25 ([E22](learning_curve_law_result.md)). By `multiplier_grows`, only a larger exponent gives an advantage that grows with data.

## One change

One expert is added to the E14 mixture: a count memory whose **contexts are read by meaning** and whose target is exact.

    p_soft(c | h) = P_KN(c | class(h₋₃), class(h₋₂), class(h₋₁))

* **class:** the cluster of the character's meaning image (512 clusters, k-means, as in E26), built from the same training text; a character with no image is its own class.
* The tables are modified Kneser–Ney counts of orders one to four, built as the character memory is, with class identities in the context positions and the character itself as the target.
* The E14 floor and cache decay stay frozen; mixture weights are refitted by EM on the development stream.

## Control

The same model with the classes shuffled among the clustered characters.

## Endpoints

1. Test bits per character at 2²³ training characters, overall and by training count, paired against E14 and against the shuffled control (article bootstrap).
2. The learning curve from 2¹⁸ to 2²³ characters for E14 and for E14 with the soft-context expert, each fitted by h + A·n^(−γ).

## Decision

* **Soft contexts pay** if the paired difference against E14 at 2²³ has an upper bound below 0 and the true classes beat the shuffled ones with an upper bound below 0; **worth having** if the gain is at least 0.02 bits.
* **The exponent rises** if the gain in bits at 2²³ is at least as large as the gain at 2¹⁸ (the curves do not converge) and the fitted γ with soft contexts exceeds E14's. If the gain shrinks with data, the advantage is a constant factor and the report says so.

## Resources

CPU only, one thread, under 25 minutes and 6 GB. No other cluster count or rerun.
