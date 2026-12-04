# What unfamiliar ink costs in a paired assignment

The uniform tile component gives an unfamiliar tile a finite cost of exactly **8,202 bits**. That entire cost cancels when the same candidate is assigned to either source. On the first 16 FIT seal-and-quotation inputs, none of the 40 paired decisions depended on the uniform component. The smallest absolute assignment margin was 0.007654 bits. The largest possible source-dependent change from smoothing the supported tiles was below 2⁻⁸¹⁷⁴ bits for every pair. [Registered check](shuowen_context_fit_audit_protocol.md) · [Numerical receipt](evidence/shuowen_context_fit_audit/replay.json)

## The cancellation and its limit

For two sources and two candidate bodies, define the margin as the crossed assignment's cost minus the matched assignment's cost. Each assignment uses every body once. Adding a fixed cost to a target therefore leaves the margin unchanged, even when the targets have different lengths. The same identity holds for any permutation of a finite candidate set. [Lean proof](../formal/ilm_theory/IlmTheory/ContextAssignment.lean)

Let p be a tile's empirical conditional probability in its destination bucket, a = 1023/1024 and u = 2⁻⁸²⁰². Its physical probability is ap + u. The positive global glyphs in each bucket have the same support on every input. The radical backoff gives each such glyph positive mass, and the quotation backoff preserves it. Every observed feature count in the fitted state lies on that support. For a tile outside the bucket's support, including a globally unfamiliar tile, only u contributes. Its 8,202 bits are a target-only offset. The length cost also depends only on the target. [Fitted law](shuowen_context_count_protocol.md)

On support the cost is −log₂(p) − log₂(a) − log₂(1 + u/(ap)). The middle term cancels because the set of supported positions depends only on the target. The last term can vary by source. For example, let the two empirical candidate masses on source A be (1/2, 1/4), and on source B be (1/4, 1/8), with each remaining row mass assigned elsewhere. The two assignment products tie at 1/16. After smoothing, the matched product exceeds the crossed product by exactly au/8. The verifier checks this difference with integers at the actual value of u. [Rational fixture](../tests/test_shuowen_context_assignment.py)

For each bucket a source-independent lower bound on positive p is its least positive global probability times 8/(8 + largest radical count total) times 4/(4 + largest feature count total). These bounds follow from the positive backoff weights and hold for every convex average over observed cue occurrences. The smallest fitted bound was 8/125192565. The source-dependent saving per supported tile is at most u/(ap ln 2). Across a pair each assignment sums nonnegative savings over the same target positions, so their difference is bounded by the larger sum. These pairs had at most six body tiles across both targets. [Per-bucket bounds and margins](evidence/shuowen_context_fit_audit/replay.json)

## FIT replay

The independent calculation used the terminal count tables and the frozen eye's returned radical weights. For 16 original FIT inputs across five arms, it reproduced all 80 free body sequences, full PNGs, suffixes and stops. It compared both candidate costs against the native scorer in each paired state. The largest probability discrepancy was 2.22 × 10⁻¹⁶ and the largest cost discrepancy was 7.11 × 10⁻¹⁵ bits. All authentic candidate positions in these FIT pairs had empirical support. Appending one new tile to the first target and two to the second exercised the 8,202-bit branch while preserving existing positions. Across those checks and the removal of common offsets, the largest numerical margin drift was 4.06 × 10⁻¹² bits. [Independent calculation](../scripts/audit_shuowen_context_fit.py)

| FIT arm | Matched assignments out of eight consecutive pairs |
| --- | ---: |
| Seal and ordered quotation | 8 |
| Seal and bag of quotation glyphs | 8 |
| Seal alone | 5 |
| Seal and paired partner's quotation | 0 |
| Quotation alone | 8 |

On the first FIT crop, the authentic opening 安福也 cost 7.0903 bits with its original quotation. Reversing the order of the physical quotation cells, while preserving the glyphs and their multiplicities, raised the cost to 9.1493 bits. The bag score was unchanged. The ordered model thus used position in this example, although both ordered and bag matched all eight FIT pairs. New-family assignment and free-answer meaning require independent evaluation. [Case and source hashes](evidence/shuowen_context_fit_audit/replay.json)

## Normalization and free decoding

There are 2⁸¹⁹² physical tiles, so the uniform component contributes exactly 1/1024 in total. The remaining empirical mixture sums to 1023/1024. Length counts plus the geometric tail sum to one over all positive lengths after division by N+1. Conditional products, the fixed 也 and deterministic stopping therefore define a normalized law on finite physical openings. A positive common affine transformation of tile mass preserves all physical ties. The decoder takes the least SHA-256 key at each tied position, then the shorter length at an exact length tie. The displayed transcript uses the smallest FIT reading of the selected tile. The replay found no aliased FIT body tiles here. A synthetic fixture with an actual alias checked the pixel and text tie rules separately.

Four tiles was the largest observed FIT body length. Beyond that point the length mass is strictly smaller than at four, while extending a prefix multiplies its conditional probability by factors at most one. No longer body can improve on its four-tile prefix. Empty bodies had infinite cost, and a seven-tile unfamiliar body had finite cost. The fixture also compared the free mode with exhaustive candidates through length five for a model whose fitted maximum was two. Three scoped Lean 4.12 results check permutation offsets, the exact smoothing counterexample and preservation of tile order. [Fixture](../tests/test_shuowen_context_assignment.py) · [Axiom audit](evidence/shuowen_context_fit_audit/axioms.txt)
