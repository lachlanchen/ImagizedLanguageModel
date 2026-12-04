# From a pictured seal to its radical and opening definition

The radical-conditioned writer identified Xu's radical on **803/1,386 crops (57.9%)** and returned the exact opening definition on **55/1,386 (4.0%)**. On the separately reserved meaning panel, both masked readers credited it with 3/24 complete meanings on DEV and 2/24 on TEST. The direct neighbour vote earned 1/24 and 2/24; the nearest training crop earned 1/24 and 0/24. All four registered lower confidence bounds were zero. The panel therefore fell short of the criterion for claiming an improvement in complete meaning. [Registered comparison](seal_radical_assessment_protocol.md) · [Numerical results](evidence/seal_radical_assessment/numerical.json) · [Masked results](evidence/seal_radical_assessment/result.json)

## What the complete cohorts establish

| Outcome | DEV, 679 families | TEST, 707 families |
|---|---:|---:|
| Correct top-ranked radical | 398 | 405 |
| Exact opening, radical-conditioned writer | 22 | 33 |
| Exact opening, direct vote over 32 training neighbours | 13 | 15 |
| Exact opening, nearest training crop | 6 | 4 |
| Exact opening, most frequent training clause | 5 | 5 |
| Target clause present in training | 202 | 233 |
| Target clause absent from training | 477 | 474 |

The radical writer gained 12 exact openings and lost 3 against direct voting on DEV; on TEST it gained 20 and lost 2. Against nearest-crop retrieval, the paired gains and losses were 20/4 on DEV and 30/1 on TEST. Its top radical was correct on 48 of its 55 exact openings. A correct heading often left the lexical distinction unresolved. For 闌, for example, the writer selected the recorded 門 radical but returned 開也, an opening action, for the dictionary's 門遮也, a barrier at the gate. [All exact wording, radical and family addresses](evidence/seal_radical_assessment/exact.jsonl.gz)

All 5,544 emitted clauses were complete and had native PNGs. The 1,123 distinct answer images decoded to their recorded wordings. No two emitted texts shared an entire image, and none of the emitted character tiles had multiple readings in the authenticated rendering inventory. Every emitted clause had appeared among the 5,626 FIT entries. None of the 951 held openings absent from that inventory was recovered exactly. [Word and pixel checks](evidence/seal_radical_assessment/numerical.json) · [Writer specification](seal_radical_writer_protocol.md)

## Meaning on the 48 reserved families

| System | DEV whole / partial / none | TEST whole / partial / none |
|---|---:|---:|
| Radical-conditioned writer | 3 / 3 / 18 | 2 / 2 / 20 |
| Direct neighbour vote | 1 / 7 / 16 | 2 / 2 / 20 |
| Nearest training crop | 1 / 4 / 19 | 0 / 1 / 23 |
| Most frequent training clause | 0 / 0 / 24 | 0 / 0 / 24 |

The table gives the primary ballot. Both readers agreed on whole credit for all 138 distinct source–answer cards. They agreed on all three categories for 136/138 cards (Cohen's κ = 0.935). On DEV the second reader assigned four radical, six direct and three nearest answers partial credit; on TEST the two ballots agreed throughout. Each condition retained all 24 cases per split, including answers identical to a control's. [Primary ballot](evidence/seal_radical_assessment/primary.ballot.json) · [Second ballot](evidence/seal_radical_assessment/secondary.ballot.json) · [Individual judgments and reasons](evidence/seal_radical_assessment/judgments.jsonl.gz)

| Radical writer against | Split | Both whole | Radical only | Control only | Neither | Difference in percentage points (95% interval) |
|---|---|---:|---:|---:|---:|---:|
| Direct vote | DEV | 1 | 2 | 0 | 21 | +8.3 (0.0, +20.8) |
| Nearest crop | DEV | 1 | 2 | 0 | 21 | +8.3 (0.0, +20.8) |
| Direct vote | TEST | 2 | 0 | 0 | 22 | 0.0 (0.0, 0.0) |
| Nearest crop | TEST | 0 | 2 | 0 | 22 | +8.3 (0.0, +20.8) |

These paired intervals resample families 10,000 times within each split. Both readers produced the same estimates. On TEST, the radical and direct writers earned whole credit on exactly the same two families. The result ledger also gives the prior and all pairings among controls. [All paired cells and intervals](evidence/seal_radical_assessment/result.json)

The first DEV gain against both direct voting and the nearest crop was **刌**. Both readers accepted the radical answer 斷也 as conveying 切也, the act of cutting. Both controls returned 斷耳也, which adds an unsupported restriction to cutting an ear. The target 切也 was absent from FIT; the credited paraphrase 斷也 was present. This was the sole complete radical-writer answer among the 27 reviewed families with target wording absent from FIT. [Original seal crop](evidence/seal_radical_assessment/specimens/e26eeaea4833e6aae4ef92acd6fcd76e1ed2a2224c1a6bb8d24acb7cd2913fd9.jpg) · [Radical answer](evidence/seal_radical_assessment/specimens/305e84b6d25be11bb8cc597cca063a2e099d4a78a4bfeaa445c27e74dbb8da10.png) · [Direct and nearest answer](evidence/seal_radical_assessment/specimens/86998ef6a43066e5a8e271be19f9a63f646187b98cff21d3c5d8bf2b1a234d24.png)

The first TEST gain against the nearest crop was **櫅**. The radical and direct writers both returned the recorded 木也, identifying a tree. The nearest crop supplied 穫刈也, referring to reaping. No family on either split earned whole credit for a control while losing it for the radical writer. [Original seal crop](evidence/seal_radical_assessment/specimens/33ebc1b6696e0f1685fa352682c7533b9e7a58826f803f3f2df634661fd89b2f.jpg) · [Radical answer](evidence/seal_radical_assessment/specimens/efe1af31cd3458df05bc00f298f9a56a270653422d0a50ad9142342ce9d7c8ee.png) · [Nearest answer](evidence/seal_radical_assessment/specimens/6525747a2322d7fce71154d008f30c9853701ecd2194a7f1109db2b8752a03ac.png)

All 1,386 source families had appeared in a previous literal dictionary-lookup assessment. The new meaning panel excluded all 48 families from the earlier Qwen comparison, then selected 24 of the 655 remaining DEV families and 24 of the 683 remaining TEST families by a source-only hash before fitting. The model received only the seal crop. The two newly assigned Classical Chinese model readers received the true catalogue head, the opening and full Xu entry, the original crop and one anonymous returned clause with its native strip. They reported general familiarity with the dictionary and relied on the supplied identifications; specific pretraining exposure is unknown. The independent recount reproduced 1,386 radical decisions, 5,544 opening grades, 384 reader–condition judgments and 24 paired intervals. [Prefit reservation](evidence/seal_radical_assessment/reservation.json) · [Recount](evidence/seal_radical_assessment/recount.json)

The original seal crops are from Kyoto University's 1873 Chen Changzhi edition, via the Seal Character Dataset, NIJL and CODH/DHII (CC BY-SA 4.0). The Xu Shen text, revised by Xu Xuan and colleagues, uses the Shuowen.org transcription (Apache-2.0). The linked answer strips are generated outputs. [Source edition and attribution](shuowen_codh_source_result.md)
