# What the seal-script reader can certify before a full gallery scan

A CODH query receives the headword, Xu entry, original explanation, short gloss, exemplar address and unrounded score of the winning reference. More than one reference can bear a headword, and distinct headwords can share a short gloss. The open and closed galleries each exclude every exemplar with the query's canonical image digest. Among the remaining references, the first address in UTF-8 order wins an exact tie. [Reader protocol](seal_gloss_reader_protocol.md) · [Native record and score kernel](../ilm/seal_gloss_reader.py)

## Bounding an omitted optical score

The fixed descriptor has 36 occupancy coordinates followed by eight gradient-orientation coordinates for each of the 36 spatial cells. The learned descriptor has 96 coordinates. Let $b$ be half the sum of the learned dot product and the occupancy dot product. Write $q_c$ and $v_c$ for the query and exemplar orientation vectors at cell $c$. Nonnegative optical coordinates and Cauchy–Schwarz give the following interval for the mean of the two full dot products.

$$
b \;\le\; s \;\le\; b+\tfrac12\sum_c\|q_c\|_2\,\|v_c\|_2.
$$

The index stores the 36 norms per reference. Each gallery provides an eligible seed whose measured score supplies a lower bound for its winner. A row can be dropped when its upper bound lies strictly below that lower bound. Taking the union of both retained sets allows a single optical rescore. Every row tied with the winner survives. The analogous top-$k$ criterion requires lower bounds from $k$ distinct heads. Multiple witnesses of one head cannot fill multiple ranks. [Lean proofs](../formal/ilm_theory/IlmTheory/SealRetrieval.lean) · [Search implementation](../ilm/seal_gloss_search.py)

## Certifying a gloss and reproducing a record

Suppose each eligible row $i$ has an interval $[L_i,U_i]$. Row $i$ can win for some assignment of independent scores in these intervals exactly when $U_i$ reaches every lower endpoint and strictly exceeds the lower endpoint of every earlier address. For sufficiency, set that row to its upper endpoint and every other row to its lower endpoint. Necessity follows by comparing a winning assignment with each endpoint. The gloss is fixed throughout the interval box exactly when every feasible winner gives that gloss. Shared image features can correlate actual scores, so the box can contain assignments the reader never produces. A common short gloss certifies that field alone. The winning reference, head and complete wording can still differ.

The implementation computes the learned scores in their original gallery layout. It evaluates the reduced optical matrix with the native float64 kernel and uses a dense optical rescore whenever distinct rows could tie for the maximum. For the complete numerical record it also checks whether the chosen optical dot is insensitive to reduction order. Products of two finite binary32 inputs fit exactly in binary64. Express them in a common power-of-two unit. If the sum of the absolute integer coefficients is at most $2^{53}$, every intermediate sum fits exactly under any grouping. If this sufficient test fails, strict mode uses the original dense optical kernel. The optical control in the full comparison also needs that kernel.

The bound implementation admits only finite binary32 coordinates with absolute value at most two and nonnegative optical values. The search uses a $2^{-29}$ absolute allowance on each candidate bound. Under IEEE round-to-nearest, let $u=2^{-53}$ and $\gamma_n=nu/(1-nu)$. Each dense 324-term sum has absolute error at most $1296\gamma_{324}$ since the products are exact. The short projections have at most 96 terms. For each residual norm a sum of eight squares, a square root and a product of two norms precede a sum over 36 cells. The products of exact norms sum to at most 1,152. A conservative relative factor $\gamma_{100}$ covers these operations, including norm rounding. Applying these bounds, the two final additions and the factor of one half gives less than $2^{-30}$ absolute error even after allowing for an independently rounded compact and full score. The smallest nonzero binary32 product is at least $2^{-298}$, within the normal binary64 range. The implementation retains extra slack when subtracting a seed allowance or comparing overlapping intervals.

The synthetic checks cover an identical canonical image under two labels, an exact three-row tie, distinct heads with the same gloss, a different-gloss tie, an empty gallery and a numerical near tie. The original address ordering, all maximizers, the selected unrounded score and the complete native record are checked separately. [Fixtures](../tests/test_seal_gloss_search.py) · [FIT replay registration](seal_gloss_search_protocol.md)

Six new public results passed the full Lean 4.12 build and axiom audit. The umbrella contains 1,016 audited results in 76 modules with 589 proof citations. The separate SpanGrammar audit brings the distinct total to 1,025. The previous canonical audit is a byte-identical prefix. The combined axiom set contains only `propext`, `Classical.choice` and `Quot.sound`. [Kernel audit](evidence/ilm_theory_axioms.txt) · [Proof graph](evidence/dynamics/lean_graph.json)

## Timing and agreement on original FIT crops

All 64 registered CODH crops returned **byte-identical complete nine-arm records**. All 128 open and closed learned decisions matched exhaustive search on every maximizing address, the resolved head, short gloss, full text, Xu ID and unrounded score. Each query excluded exactly one identical canonical image. Every scoped maximum in this cohort was unique. Synthetic fixtures exercise the tied cases. [Per-query decisions and paired times](evidence/seal_gloss_search/replay.json)

| Gallery | Eligible exemplar comparisons across 64 queries | Retained for optical rescoring | Range retained per query |
|---|---:|---:|---:|
| Open, 13,371 exemplars | 855,680 | 257 | 1–41 |
| Closed, 11,676 exemplars | 747,200 | 257 | 1–37 |

A warm pass comprises 64 original images or their precomputed query vectors. The table reports median wall time over six paired passes in alternating order on one CPU. Index construction took 0.193 s and used 5,776,272 bytes for the two additional arrays. The entire verification and timing process took 27.16 s and peaked at 647 MiB resident. [Replay code](../scripts/replay_seal_gloss_search.py)

| Work per pass | Exhaustive reader | Two-stage search | Time change |
|---|---:|---:|---:|
| Both learned galleries, compact scores | 0.375 s | 0.168 s | −55.2% |
| Both learned galleries, portable exact scores | 0.375 s | 0.475 s | +26.7% |
| Original image through all nine arms, exact records | 1.099 s | 1.174 s | +6.8% |

Compact search reproduced all 128 native score bit patterns on NumPy 2.2.6. The sufficient order-independence check declined the selected optical dot for at least one scope on each of the 64 queries, so portable strict search recomputed the full optical scores every time. The nine-arm reader also uses those scores for its optical control. Pruning saved time for the compact learned lookup on this host. The end-to-end comparison records a slowdown for the strict reader. These timings and scope counts describe original FIT queries only.

A separate follow-up counted what the first-stage intervals alone determined after scoring the seed and before rescoring the other surviving optical rows. They fixed the address on 16/64 queries in each gallery. They fixed the headword and short gloss on 24/64 open queries and 25/64 closed queries. Thus several queries already had a determinate lexical answer while more than one exemplar address remained feasible. Every first-stage gloss certificate on these FIT queries also fixed the head. The synthetic shared-gloss fixture supplies the distinct-head case. A certificate here proves agreement with the reader's decision. Correctness against Xu's entry is a separate assessment. [First-stage recount](evidence/seal_gloss_search/first_stage.json) · [Counting code](../scripts/check_seal_gloss_first_stage.py)
