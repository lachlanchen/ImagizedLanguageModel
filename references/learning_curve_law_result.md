# E22: a power law predicts the count memory's learning curve (result)

**At two, four and eight times the registered amount of text, the count memory's loss is within 0.06 bits of a power law fixed in advance. The fourth size, sixteen times, would have exceeded the registered memory ceiling and was not built.**

[Protocol, with the predictions fixed before any larger memory was built](learning_curve_law_protocol.md) · evidence: [`result.json`](evidence/e22_learning_curve_law/result.json) · code: [`scripts/e22_learning_curve_law.py`](../scripts/e22_learning_curve_law.py) · theorems: `Efficiency.lean`

| Training characters | Predicted | Measured | Error | Build CPU-seconds | Tables |
|---|---:|---:|---:|---:|---:|
| 2²³ (check) | 6.078 (registered in E14c) | 6.078 | | 11 | 292 MB |
| 2²⁴ | 5.821 | 5.777 | −0.044 | 24 | 509 MB |
| 2²⁵ | 5.599 | 5.543 | −0.056 | 44 | 879 MB |
| 2²⁶ | 5.413 | 5.419 | +0.006 | 93 | 1.49 GB |
| 2²⁷ | 5.257 | not built | | | about 11 GB of working memory needed; the ceiling was 9 |

* **Registered decision:** all measured sizes are inside the 0.10-bit tolerance; the rule required all four, so the outcome is "within tolerance at the sizes that fitted", not a full confirmation.
* The 2²³ memory was rebuilt by the chunked method used for the larger ones and reproduced the registered 6.078 exactly.
* **Refit on all nine points:** h = 4.37 bits, γ = 0.249 (root-mean-square error 0.025 bits). The fixed fit was h = 4.45, γ = 0.254.

## What the law says

* **Halving the excess loss costs about 16 times the text** (2^(1/γ) with γ = 0.25). From 2²³ to 2²⁶ characters the excess over h fell from 1.70 to 1.04 bits.
* The limit h ≈ 4.4 bits is what a memory of three preceding characters approaches on this text, however much of it there is. A learner that is to go below it needs longer context or another source, not more counts.
* **Secondary (no threshold):** the full count system, with page cache and exact-match copying, on the 2²⁶ memory scores **5.270** bits per character, against 5.860 on 2²³. Building and fitting took 124 CPU-seconds.

## Run record

The first invocation scored the memory without the floor for unseen characters and reported an infinite loss; it was stopped. The floor is chosen on the development stream exactly as in E14c, which the protocol's "counts alone" refers to. No size had been compared with its prediction before the correction.
