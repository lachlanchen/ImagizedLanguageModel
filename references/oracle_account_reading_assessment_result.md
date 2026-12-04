# Sign order improves readings within Heji and loses accuracy on Huadong

A reader trained on Heji sign sequences correctly identified more signs on held Heji pieces when it used their original order. On **164 Huadong pieces**, using that same model of sign order lost **299** correct identifications on the hand copies and **88** on the rubbings relative to reading one sign at a time. The registered transfer criterion failed on both views. The original order did beat processing the same signs in hash order on both collections. All inputs use the publisher’s sign boundaries and reading order. [Protocol](oracle_account_reader_protocol.md) · [Full results](evidence/oracle_account_assessment/result.json)

| Collection and view | Pictured, labelled sites | Ordered | Optical | Hash order | Reversed | Ordered minus optical, pp [95% interval] | Ordered minus hash order, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heji hand copies | 8,195 | 6,834 | 6,441 | 5,460 | 5,103 | +4.06 [3.10, 5.00] | +14.49 [13.34, 15.68] |
| Heji rubbings | 8,215 | 6,067 | 5,274 | 4,421 | 4,111 | +7.88 [6.75, 9.01] | +17.05 [15.80, 18.28] |
| Huadong hand copies | 7,432 | 4,684 | 4,983 | 3,933 | 3,873 | −3.18 [−4.61, −1.82] | +9.73 [7.79, 11.65] |
| Huadong rubbings | 7,437 | 2,703 | 2,791 | 2,114 | 2,127 | −2.23 [−3.94, −0.69] | +6.50 [4.86, 8.05] |

Counts pool eligible sites. Each paired difference gives equal weight to each physical piece after pooling its eligible sites. Intervals are the 2.5th and 97.5th percentiles of 10,000 paired draws over pieces, with PCG64 seed 20261205 and sorted piece IDs. The decision required a positive lower limit against both optical and hash order in both Huadong views. On Huadong hand copies the ordering model gained 460 individual sites and lost 759 against optical. On rubbings it gained 535 and lost 623. The rubbings and hand copies of the same signs share a piece and an edition target. [Independent paired recount](evidence/oracle_account_assessment/recount.json)

| Fully labelled, fully pictured lines | Eligible | Ordered exact | Optical exact | Hash order exact | Reversed exact |
|---|---:|---:|---:|---:|---:|
| Heji hand copies | 647 | 372 | 264 | 163 | 123 |
| Heji rubbings | 650 | 271 | 138 | 103 | 65 |
| Huadong hand copies | 781 | 70 | 78 | 53 | 43 |
| Huadong rubbings | 783 | 27 | 28 | 21 | 19 |

The Huadong edition supplies complete identity sequences for 783 of 968 lines. Only 22 of these sequences occurred in full during training. On fully pictured complete lines with previously unseen transcripts, ordered and optical readers recovered 50 and 60 of 759 hand copies, and 14 and 17 of 761 rubbings. For Heji, 160 of 650 complete transcripts occurred in training. Ordered and optical recovered 230 and 162 of 488 fully pictured new hand-copy lines, and 155 and 72 of 490 new rubbing lines. Including lines with missing images in the whole-line denominator gives 650 on Heji and 783 on Huadong for each view and adds no correct lines. [Heji site and line ledger](evidence/oracle_account_assessment/heji.judgments.jsonl.gz) · [Huadong ledger](evidence/oracle_account_assessment/huadong.judgments.jsonl.gz)

## Source coverage and probabilities

The original-address check recovered 14,552 training lines from 8,927 Heji pieces, 1,626 held Heji lines from 985 pieces, and 968 Huadong lines from 164 pieces. Four further groups had no nonconstant image in either view. No training group matched a complete nonempty held image strip of the same view. The assessment kept every pictured position with an edition ID, including 81 Heji positions and 341 Huadong positions per view whose IDs were outside the 1,541-class model vocabulary. Pictured sites with no edition label totalled 1,072 and 1,958 on Heji hand copies and rubbings, respectively, and 220 and 259 on Huadong. Labelled sites lacking pictures totalled 23 and 3 on Heji and 5 and 0 on Huadong. [Source and exclusion receipt](evidence/oracle_account_assessment/roster.json)

Among pictured sites with supported IDs, mean negative log probability of the edition ID fell from 1.054 to 0.865 nats on Heji hand copies and from 1.720 to 1.336 on rubbings. It rose from 1.817 to 2.129 on Huadong hand copies and from 3.574 to 3.862 on rubbings. The published ledgers retain the actual attached probabilities and every original-position prediction for all four conditions. The joint release was authenticated before the reference join, including all 20,752 distribution arrays, their 223,568,280 float64 values, row normalization, reported winners, confidences and exact byte hashes. An independent recount checked the joined edition IDs against the separately prepared project transcription for all 1,149 held pieces and reproduced the totals, paired gains and losses, and piece-level intervals. [Joint release](evidence/oracle_account_reading/freeze.json) · [Scorer](../scripts/score_oracle_account_reading.py) · [Recount](../scripts/recount_oracle_account_assessment.py)

## First original transitions

These are the first source-ordered changes from wrong to correct and from correct to wrong when the ordered reader replaces the optical reader. Positions are zero-based. Each PNG preserves the entire original strip at 64 pixels per cell.

| Collection and view | First gain | First loss |
|---|---|---|
| Heji hand copies | H2/0, position 1. [Strip](evidence/oracle_account_assessment/specimens/heji-facsimile-gain.png) | H37/0, position 2. [Strip](evidence/oracle_account_assessment/specimens/heji-facsimile-loss.png) |
| Heji rubbings | H2/0, position 1. [Strip](evidence/oracle_account_assessment/specimens/heji-rubbing-gain.png) | H41/1, position 7. [Strip](evidence/oracle_account_assessment/specimens/heji-rubbing-loss.png) |
| Huadong hand copies | HD102/2, position 12. [Strip](evidence/oracle_account_assessment/specimens/huadong-facsimile-gain.png) | HD102/0, position 0. [Strip](evidence/oracle_account_assessment/specimens/huadong-facsimile-loss.png) |
| Huadong rubbings | HD102/1, position 0. [Strip](evidence/oracle_account_assessment/specimens/huadong-rubbing-gain.png) | HD102/2, position 1. [Strip](evidence/oracle_account_assessment/specimens/huadong-rubbing-loss.png) |

The Huadong facsimile loss changed the edition’s `jbgbxt897u` to `89m3dkhxyy`. On the next line’s rubbing the optical reading of its initial sign was `i3lktxnh52`, and ordered context recovered `jbgbxt897u`. These are matches to editorial sign IDs. The measurement assumes the given sign boxes and order. Proposition meaning and autonomous reading of an unsegmented bone require separate evidence. The images come from OBIMD (Bang Li and colleagues, CC BY 4.0). All Huadong pieces were held from this fit; the public collection and some pieces had been used in earlier project studies. [Original dataset and licence](https://huggingface.co/datasets/KLOBIP/OBIMD) · [Source article](https://doi.org/10.1038/s41597-026-06967-0)
