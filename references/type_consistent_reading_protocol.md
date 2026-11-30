# E24: reading an old page as a decipherment (registered protocol)

Registered 30 November 2026, after E19's result and before any code for this test was written.

## Observed failure

In [E19](contextual_reading_result.md) the reader decided every position by itself and read 22 % of a seal page. A page shows the same sign many times. Each occurrence was decided separately, so the reader could read one sign as different characters in different places, and the evidence of its many contexts was never pooled.

## One change

Every occurrence of the same sign must be read as the same character, as in the decipherment of a substitution cipher, with shape as the prior. For a sign *g* with image *x* and occurrences at positions *t*₁ … *t*ₘ:

    score(c) = β · s(x, c) / τ + Σᵢ log p(c | text read before tᵢ)

* The shape term counts once, because the sign was seen once; the context term counts once per occurrence.
* *s*, τ, the frozen E14 count system *p* and β are those of E19 (β = 2 for seal, 1 for clerical). Nothing is fitted or trained.
* **Rounds:** start from E19's reading. In each round the context terms are computed from the previous round's reading, every sign is re-decided, and the page is rewritten. Three rounds, fixed.

## Scope stated in advance

The test page was re-rendered with one historical image per character, so all occurrences of a character are the same image and grouping them is exact. On a real inscription the occurrences of a sign differ and must first be grouped by shape; this test measures what pooling is worth once that is done.

## Endpoints

On the 262,144 test targets of the seal page and of the clerical page, after each round:
1. the share of re-rendered characters read correctly, and its paired difference from E19's reader, with the article bootstrap;
2. bits per character of the frozen count system on the page as read, minus the modern page's 5.860.

## Decision

* **Pooling a sign's occurrences helps** if the round-3 accuracy exceeds E19's with a lower bound above 0 on both pages.
* **A modern memory reads a seal page** if endpoint 2 for seal at round 3 is below 1 bit, the bar of E17 and E19.
* Each can fail by itself. No other number of rounds is reported as the result, and there is no rerun.

## Resources

CPU only, at most 2 threads, 6 GB and 45 minutes; each round is saved, so a restart loses at most one.
