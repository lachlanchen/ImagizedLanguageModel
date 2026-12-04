# Shuowen radical grouping in oracle-bone sign restoration

Pooling the neighbours of an erased sign pair by their *Shuowen Jiezi* radical changed which pair was drawn on eight development lines and nine test lines compared with identity-only counts. Every changed answer missed the edition pair under both groupings. All three treatments recovered the same 86 of 803 development pairs and the same 48 of 679 test pairs. This was a supplemental comparison of historical grouping for a fixed count restorer. [Protocol](oracle_inscription_release_protocol.md) · [Joint freeze](evidence/obimd_sign_pair/freeze.json)

| Cohort | Grouping | Both edition labels | First sign | Second sign | Mean exact rate across pieces |
|---|---|---:|---:|---:|---:|
| DEV · 803 lines, 588 pieces | Identity only | 86 | 147 | 158 | 8.90% |
| DEV | Authentic radical | 86 | 148 | 158 | 8.90% |
| DEV | Frequency-binned reassignment | 86 | 147 | 159 | 8.90% |
| TEST · 679 lines, 562 pieces | Identity only | 48 | 97 | 110 | 7.63% |
| TEST | Authentic radical | 48 | 97 | 110 | 7.63% |
| TEST | Frequency-binned reassignment | 48 | 97 | 110 | 7.63% |

Each pairwise comparison had **zero gains and zero losses** on both cohorts. The observed within-piece differences were all zero, so each paired 95% bootstrap interval was [0, 0] percentage points. The calculation gave each piece equal weight and resampled whole pieces 10,000 times with PCG64 seed 20261208. These intervals reflect the absence of observed transitions. Performance on other inscriptions remains open. [Numeric tables and intervals](evidence/obimd_radical_assessment/result.json) · [DEV piece differences](evidence/obimd_radical_assessment/dev.pieces.json) · [TEST piece differences](evidence/obimd_radical_assessment/test.pieces.json)

**Training and coverage.** There were 22,313 eligible training observations spanning 6,780 distinct ordered target pairs. Of 1,327 pictured training sign labels, 629 had an unambiguous assignment to one of 326 dictionary radicals. They accounted for 34,540 of 44,469 pictured labeled occurrences. The frequency-binned rotation changed 623 assignments covering 26,964 occurrences. At prediction time the graph received optical estimates for the two pictured neighbours. The table counts the radical assignments actually available at those two inputs and, separately, the assignments obtained from the edition's flank identities. The identity-only arm always omitted the radical pooling step. [Frozen fit](evidence/obimd_sign_pair/graph_fit.json) · [Coverage tables](evidence/obimd_radical_assessment/result.json)

| Cohort and origin of flank labels | Both covered | Left only | Right only | Neither |
|---|---:|---:|---:|---:|
| DEV optical inputs | 523 | 163 | 92 | 25 |
| DEV edition flanks | 355 | 225 | 110 | 113 |
| TEST optical inputs | 445 | 132 | 80 | 22 |
| TEST edition flanks | 304 | 190 | 95 | 90 |

Every mapped optical flank also had a training count available on its own side in each radical arm. Authentic grouping gave 40/523 exact development pairs and 37/445 exact test pairs when both optical flanks were covered. The corresponding counts with neither covered were 4/25 and 0/22. Reassigned radicals changed the chosen pair relative to authentic radicals on four lines in each cohort. [DEV row ledger](evidence/obimd_radical_assessment/dev.rows.jsonl.gz) · [TEST row ledger](evidence/obimd_radical_assessment/test.rows.jsonl.gz)

**Target support.** All three arms could choose only ordered pairs observed in the eligible training windows. A separate recount found 9,275 distinct adjacent labeled pairs anywhere in the training groups. The following strata retain every line, including 15 development and 11 test targets with one sign outside the exemplar bank. The numerator is identical for all three groupings. [Stratified counts](evidence/obimd_radical_assessment/result.json)

| Definition of a seen pair | DEV seen | DEV unseen | TEST seen | TEST unseen |
|---|---:|---:|---:|---:|
| In an eligible training window | 86/630 | 0/173 | 48/530 | 0/149 |
| Adjacent anywhere in a training group | 86/653 | 0/150 | 48/549 | 0/130 |

The scorer authenticated both cohorts before opening either reference bank. All 4,446 frozen predictions matched their declared pair of native FIT exemplar bitmaps in order. Replaying the neighbour counts with integer numerators reproduced every top pair under the registered lexical tie rule. No emitted pair reproduced both original held crop bitmaps exactly. Edition-label credit permits different handwriting for the same sign. The archived images and original crops are credited to KLOBIP/OBIMD under CC BY 4.0. [Scorer](../scripts/score_obimd_radical_groups.py) · [Synthetic checks](../tests/test_obimd_radical_assessment.py)
