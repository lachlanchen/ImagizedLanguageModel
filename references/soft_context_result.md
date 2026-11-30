# E28: contexts read by meaning class (result)

**They pay, by 0.006 bits per character at full data, and the gain shrinks as text grows (0.016 bits at 2¹⁸ characters). The exponent does not rise.**

[Protocol, registered before any code](soft_context_protocol.md) · evidence: [`result.json`](evidence/e28_soft_context/result.json) · code: [`scripts/e28_soft_context.py`](../scripts/e28_soft_context.py)

| Training characters | 2¹⁸ | 2¹⁹ | 2²⁰ | 2²¹ | 2²² | 2²³ |
|---|---:|---:|---:|---:|---:|---:|
| Gain from the soft-context expert (bits) | −0.016 | −0.016 | −0.014 | −0.011 | −0.009 | −0.006 |

* At 2²³: −0.0061 [−0.0092, −0.0040] against E14, and the same against shuffled classes, which give nothing.
* **Registered decisions: pays, yes; worth having, no (below 0.02 bits); the exponent rises, no.**
* Fitted exponents on these six sizes: 0.232 without and 0.235 with the expert.

A count memory whose contexts are merged into 512 classes learns faster and saturates sooner at a worse floor. Mixed with the exact memory it can only help where the exact memory is still short of evidence, which is less of the text at every doubling. Hard classes of meaning, on either side of the prediction, shift the curve by a constant.
