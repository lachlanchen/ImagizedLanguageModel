# Looking up a seal image with an exact exemplar address

The lexical lookup returns the same head, short gloss, Xu entry ID, full text, exemplar address and visual head as the published open-gallery reader. It reads the original model files. From the repository root, run the following command with a seal crop in PNG or JPEG format. The optional HTML card shows the source and the selected exemplar.

```sh
python -m scripts.lookup_seal crop.png --html reading.html
```

In Python, load the state once with `LexicalLookup.load("models/seal_gloss_reader")` from `ilm.seal_lexical_lookup`. Pass image bytes to `.read()` for the six-field record. The method `.read_with_diagnostics()` also reports the canonical-image exclusion count, status, number of retained rows and search route. A blank image and an entirely excluded gallery both yield six null fields. Their respective routes are `empty` and `no_eligible`. [Lookup](../ilm/seal_lexical_lookup.py) · [CLI](../scripts/lookup_seal.py)

## Why the returned address is exact

The two implementations receive the same frozen binary32 descriptors from a single query encoding. For each exemplar the native reader averages a 324-coordinate optical dot product and a 96-coordinate embedding dot product. Its CPU einsum accumulates in binary64. The faster first pass computes both products by CPU binary32 matrix-vector multiplication, converts their results to binary64, and then averages. Both searches exclude every row with the query's canonical image hash.

Assume binary32 inputs and CPU round-to-nearest IEEE arithmetic with gradual underflow, with each product used once and each accumulation path containing at most one product rounding and n−1 addition roundings. Fused multiply-add also satisfies this premise. It allows a different grouping of terms in each row. The argument applies to the specified CPU operations and identical descriptor bits. A reduced-precision backend such as TF32 requires its own bound.

Write γₘ(u) = mu/(1−mu) with u₃₂ = 2⁻²⁴ and u₆₄ = 2⁻⁵³. The runtime checks that the binary64 sum of squares of every descriptor is at most 1 + 1/64. The exact sum is at most (1 + 1/64)/(1 − γ₆₄₈(u₆₄)) < 17/16. Binary32 squares are exactly representable in binary64. Cauchy–Schwarz therefore bounds the sum of absolute coordinate products by 17/16 for each dot. Nonfinite sums or a failed guard select the original dense calculation.

For a product or addition, a rounded normal result differs from its exact value by a relative factor of at most u. Multiplying these factors along a term's path bounds its relative error by γ₂ₙ(u), since (1 + u)²ⁿ ≤ 1/(1 − 2nu). Summing the absolute term errors gives γ₂ₙ(u) times the sum of absolute products. A binary32 underflow can additionally contribute an absolute error below 2⁻¹²⁶ per operation. There are fewer than 2n such operations and their accumulated errors grow by at most 1/(1−2nu₃₂). Binary64 sums of binary32 products are integer multiples of 2⁻²⁹⁸ before rounding and cannot underflow in this calculation.

For n = 324 and 96, the sum of the dot errors divided by two is at most

```text
(17/32) Σₙ [γ₂ₙ(u₃₂) + γ₂ₙ(u₆₄)] + Σₙ n·2⁻¹²⁶/(1−2n u₃₂).
```

The two binary64 final adds together contribute less than 8u₆₄ to the score difference, since both views have magnitude below 2 even after dot rounding. Halving is exact. The resulting bound is below 0.00002660, smaller than the fixed E = 2⁻¹⁵ = 0.000030517578125. This numerical allowance was fixed before observing the FIT queries. [Registration](seal_lexical_lookup_protocol.md)

Let M be the largest approximate eligible score. Its row has native score at least M−E. Every row with approximate score strictly below M−2E has native score strictly below M−E, so every native maximizer lies in the retained set. The implementation rounds the cutoff outward, retaining equality. A singleton certifies the address. When two or more rows survive, both original dense kernels run on their full arrays, and the first eligible native maximum wins. Two exemplars can share even the entire entry text while differing in address. The existing interval theorem characterizes the possible first address, and its gloss corollary explains the weaker field-only guarantee. [SealRetrieval.lean](../formal/ilm_theory/IlmTheory/SealRetrieval.lean)

## Measured FIT replay

All 32 original FIT crops returned the six native fields exactly. Each query excluded its own canonical image and certified a unique first address. Across 427,872 exemplar scores the largest observed difference was 8.503 × 10⁻⁸. Separate fixtures exercised the dense fallback, including two distinct addresses with equal native scores and a binary32 tie that concealed the higher native score at the later address. Both fresh CLI processes produced byte-identical HTML for the first FIT crop. [Per-query receipt](evidence/seal_lexical_lookup/fit32.json) · [Fixtures](../tests/test_seal_lexical_lookup.py)

| Operation | Certified lookup | Dense open lookup | Dense time / certified time |
| --- | ---: | ---: | ---: |
| Gallery ranking, encoded query | 3.641 ms | 7.031 ms | 1.93× |
| Original image to six fields | 6.469 ms | 9.531 ms | 1.47× |

Times are per image, using the median of six alternating 32-image batches on one i9-14900K core with OpenBLAS 0.3.29. The released reader, which also computes the additional control arms, took 18.295 ms per image. Loading the common state took 1.082 s. Checking the gallery norms added 7.63 ms once. With interpreter startup, model load and HTML output, the single fresh CLI calls each took 3.03 s. The full audit including its child processes peaked at 734,932,992 bytes in a 2 GiB cgroup with zero swap. A separate same-host synthetic check observed round-to-nearest and preserved the binary32 subnormal 2⁻¹²⁷ both as a product and as an input in both GEMV widths. Queries that require dense fallback incur the cost of both passes. [Replay script](../scripts/replay_seal_lexical_lookup.py) · [Recorded timing samples](evidence/seal_lexical_lookup/fit32.json)
