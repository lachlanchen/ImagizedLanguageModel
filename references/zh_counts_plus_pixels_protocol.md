# E11: counts plus pixels for Chinese, registered protocol

Registered 29 November 2026, after the E4 glyph and table arms finished and before any code for this comparison was written.

## Observed failure

In E4 the pure pixel lexicon (G) wins the tail by a wide margin but loses overall ([decision](evidence/e4_zh/summary.json)):

| Target seen in training | G − T (bits per character) |
|---|---:|
| never | −19.8 [−21.8, −19.2] |
| 1–9 times | −3.9 [−5.1, −2.4] |
| all targets | +1.32 [+1.23, +1.40] |

A function of pixels with $B$ bits cannot store arbitrary per-character frequencies (`memorization_capacity`, `unmemorizable_labeling`). That is rote information, which a table or a count memory stores directly. In English, PTLM pairs a count memory with a pixel lexicon for exactly this reason.

## One bounded change

Pair each E4 model with a **character count memory**, as a mixture $q=\lambda\,q_{\text{KN}}+(1-\lambda)\,q_{\text{arm}}$:

* **The memory.** Interpolated Kneser–Ney of order 4 over the same 2²³ training characters, with modified discounts from the count-of-counts (the E9 code). Its base is a uniform floor over Ω, mixed in with weight ε, so every character of Ω has positive probability. It is built with `RunMemory.build`, with the character ids of Ω as the vocabulary.
* **Mixture weights.** λ (per arm) and ε are chosen on a **development set**: the first 2¹⁸ characters of training-pool articles that come after the 2²³-character training stream. That text is used neither in the counts nor in any fit. The grid is λ ∈ {0.1, …, 0.9} and ε ∈ {10⁻⁶, 10⁻⁵, 10⁻⁴, 10⁻³}.
* **Nothing is retrained.** The E4 models are frozen; only their target probabilities on the development and test sets are needed.

## Endpoints

On the same 262,144 test targets:

1. Bits per character of the memory alone and of each mixture: KN+T, KN+G, and KN+GT when GT is available. Overall, and by the E4 frequency bins.
2. Paired KN+G − KN+T and KN+G − T, with the article bootstrap.
3. Compute: the memory's build time on this CPU, against each arm's training time.

## Decision

* **Counts plus pixels is the better Chinese model** if the KN+G − KN+T upper bound is below 0 overall, *and* KN+G beats KN+T on unseen and 1–9 targets.
* **Otherwise,** report which pairing wins in which bin.

There is no other memory order, no retraining and no other grid.
