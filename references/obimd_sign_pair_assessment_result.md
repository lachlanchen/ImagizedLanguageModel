# Restoring two erased signs in OBIMD facsimiles

The learned writer restored both edition sign identities on 76 of 803 development lines (9.46%) and 50 of 679 test lines (7.36%). Optical recognition followed by context counts restored 103 (12.83%) and 51 (7.51%). Both cohorts missed the registered criterion for improvement. The learned writer did recover more individual signs than the count model in both cohorts. [Assessment protocol](obimd_sign_pair_assessment_protocol.md) · [Development results](evidence/obimd_sign_pair_assessment/dev.result.json) · [Test results](evidence/obimd_sign_pair_assessment/test.result.json)

## Ordered pairs and individual signs

Each row counts correct edition identities for the signs actually drawn. Joint top five counts lines whose ordered pair appeared anywhere in the five highest-probability pairs. Each available arm returned five joint pairs and five marginal sign candidates per position on every enrolled prediction.

| Cohort | Method | Lines | Both | First sign | Second sign | Either | Joint top five |
|---|---|---:|---:|---:|---:|---:|---:|
| DEV | Learned | 803 | 76 | 188 | 173 | 285 | 191 |
| DEV | Optical counts | 803 | 103 | 169 | 174 | 240 | 206 |
| DEV | Position and frequency | 803 | 54 | 141 | 90 | 177 | 162 |
| DEV | Exchanged context | 763 | 51 | 159 | 133 | 241 | 146 |
| TEST | Learned | 679 | 50 | 143 | 118 | 211 | 116 |
| TEST | Optical counts | 679 | 51 | 112 | 102 | 163 | 113 |
| TEST | Position and frequency | 679 | 36 | 110 | 69 | 143 | 97 |
| TEST | Exchanged context | 654 | 37 | 118 | 95 | 176 | 91 |

For the learned writer, selecting the most probable **joint pair** changed 442 of 803 development predictions relative to composing the two marginal winners. The joint rule gained 32 exact pairs and lost one, giving 76 exact against 45. On TEST it changed 391 of 679 predictions, gained 16 and lost one, giving 50 exact against 35. Marginal top-five coverage for the first and second signs was 345 and 331 on DEV, and 264 and 250 on TEST. These are readouts of the same saved pair distribution. [Development case ledger](evidence/obimd_sign_pair_assessment/dev.scores.jsonl.gz) · [Test case ledger](evidence/obimd_sign_pair_assessment/test.scores.jsonl.gz)

## Paired comparisons across inscription pieces

The criterion required the lower 95% bound on the learned excess in both-sign accuracy to exceed zero against *each* of optical counts and exchanged context. The table gives paired line counts and equal-piece-weighted differences in percentage points. Each interval comes from 10,000 bootstrap draws of whole pieces, retaining all eligible groups within each sampled piece. Related pieces can share a duplicate-line component. DEV contains 525 components and TEST contains 550.

| Cohort and control | Lines / pieces | Both correct | Learned only | Control only | Neither correct | Learned minus control, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| DEV optical counts | 803 / 588 | 37 | 39 | 66 | 661 | −3.41 [−6.02, −0.86] |
| DEV exchanged | 763 / 569 | 34 | 42 | 17 | 670 | +2.29 [+0.51, +4.15] |
| DEV position and frequency | 803 / 588 | 41 | 35 | 13 | 714 | +2.40 [+0.70, +4.12] |
| TEST optical counts | 679 / 562 | 20 | 30 | 31 | 598 | −0.21 [−2.75, +2.27] |
| TEST exchanged | 654 / 551 | 24 | 25 | 13 | 592 | +1.95 [−0.09, +3.99] |
| TEST position and frequency | 679 / 562 | 29 | 21 | 7 | 622 | +2.31 [+0.71, +4.00] |

The exchange uses the first subsequent line in cyclic cohort order with the same length and gap position on a different piece. Forty DEV lines (32 pieces, 40 of 94 length/position strata) and 25 TEST lines (17 pieces, 24 of 78 strata) lacked a donor. They contribute to every ordinary-arm denominator. On lines with a donor the learned writer restored 76/763 and 49/654 pairs. The complete development and test rosters were fixed before fitting. Both sets of predictions shared a single freeze before either reference join. [Development reservation](evidence/obimd_sign_pair_assessment/reservation.json) · [Test reservation](evidence/obimd_sign_pair_assessment/test_reservation.json) · [Joint native release](evidence/obimd_sign_pair/freeze.json)

## Exposure and edition coverage

The training bank contains 1,327 sign classes. Fifteen development pairs and eleven test pairs have one out-of-vocabulary sign. No pair has two. All remained in the main denominators. Across all four methods, every exact held pair had occurred as adjacent signs in a training line. The original training pair was absent on 150 DEV and 130 TEST lines, including 135 and 119 where both individual signs were in the output inventory.

| Training exposure of the two signs and their immediate flanks | DEV lines | Learned / optical counts exact | TEST lines | Learned / optical counts exact |
|---|---:|---:|---:|---:|
| Four-sign sequence seen | 262 | 62 / 91 | 174 | 32 / 39 |
| Four-sign sequence unseen | 363 | 4 / 7 | 336 | 5 / 9 |
| Flank identity unavailable | 178 | 10 / 5 | 169 | 13 / 3 |

The learned writer restored 361/1,550 signs with edition-supplied Han readings on DEV and 261/1,297 on TEST. It restored 0/43 and 0/45 private-use-mapped signs, and 0/13 and 0/16 signs with other mapped scalars. Every erased sign had a supplied scalar in these cohorts. Missing flank identities still occurred. A private-use character is an edition mapping, and exactness requires matching the raw sign class even when two classes display similar forms or readings. The result files give the per-sign readouts and equal-piece rates for each arm and stratum. Earlier project work used the public OBIMD facsimiles. The data owner found zero cross-split complete line or masked-source duplicates, with one reused crop between TRAIN and DEV and none between TRAIN and TEST. [Source preparation and independent replay](obimd_gap_data_result.md)

## First changes in release order

The examples are the first line where the learned writer alone recovered both signs and the first where optical counts alone did so, separately for each cohort. Positions are zero based. The strings below are the edition's readings of the two sign classes. The linked archives contain the masked line, authentic erased crops and both actual answer PNGs. Each answer uses the original training exemplars for its predicted classes.

| Cohort | Transition | Piece / group / first erased slot | Erased pair | Learned | Optical counts |
|---|---|---|---|---|---|
| DEV | Gain | H10401 / 1 / 5 | 旬亡 | 旬亡 | 允雨 |
| DEV | Loss | H12010 / 0 / 3 | 今日 | 王賓 | 今日 |
| TEST | Gain | H10639 / 0 / 3 | 貞王 | 貞王 | 巳卜 |
| TEST | Loss | H12106 / 0 / 5 | 今月 | 旬亡 | 今月 |

Each ZIP has `first_gain/` and `first_loss/` directories containing `source.png`, `reference.png`, `learned.png` and `optical_count.png`. KLOBIP’s Oracle Bone Inscriptions Multi-modal Dataset supplies the facsimile hand-copy crops under CC BY 4.0. The public result binds each specimen to its raw glyph IDs, Parquet row addresses and image digests. [Development specimen pixels](evidence/obimd_sign_pair_assessment/dev.specimens.zip) · [Test specimen pixels](evidence/obimd_sign_pair_assessment/test.specimens.zip) · [Source attribution](../datasets/ilm_etym/README.md)

An independent traversal of the original inscription JSONL and facsimile Parquet recovered all 2,964 hidden positions. It verified 5,863 rendered answer instances against their training exemplars, reconstructed the training phrase exposure, reproduced the paired intervals, and compared both gains and losses to the original crops. Six separately restored CLI processes also reproduced all three unexchanged methods on the first line of each cohort. The grader measures restoration of an editorial transcription. The study includes no human semantic judgments, and the target imagery consists of standardized hand-copy crops. [Independent recount](evidence/obimd_sign_pair_assessment/recount.json) · [CLI replay](evidence/obimd_pair_cli_replay/receipt.json)
