# Reading an Egyptian lemma from a new spelling

Nearest-spelling lookup recovered more edition lemma IDs than the ordered sign reader on both splits. The ordered reader recovered 88 of 330 previously unseen word occurrences on development and 98 of 331 on test. Allowing it to use longer sign sequences improved on the matched bag of signs in both splits. The registered decision required improvement over **both** controls on each split and failed on each. [Registered decision](tla_open_form_assessment_protocol.md) · [Independent recount](evidence/tla_open_form_assessment/recount.json)

| Unseen word occurrences | DEV (330) | TEST (331) |
|---|---:|---:|
| Ordered signs and context, exact lemma | 88 | 98 |
| Nearest FIT spelling, exact lemma | 111 | 114 |
| Bag of signs and context, exact lemma | 54 | 44 |
| Context alone, exact lemma | 0 | 0 |
| FIT frequency alone, exact lemma | 0 | 0 |
| Original reader, abstentions | 330 | 331 |

The five readers that supplied a lemma answered every unseen word. The ordered reader replaced 242 development abstentions and 233 test abstentions with an incorrect lemma ID. All 3,239 words had an aligned publisher annotation. Replaying the old reader on the 522 original source PNGs confirmed that all six arms returned the identical complete record at every one of the 2,578 familiar word positions. The ordered reader's lemma totals, including these positions, were 1,071/1,514 and 1,261/1,725. [Native release](evidence/tla_open_form_reading/freeze.json) · [Word ledger](evidence/tla_open_form_assessment/scores.jsonl.gz)

| Ordered minus control | Gains / losses | Equal-component difference in percentage points | Paired 95% interval |
|---|---:|---:|---:|
| DEV, nearest spelling | 18 / 41 | −5.96 | −10.17 to −1.39 |
| DEV, bag of signs | 45 / 11 | +9.26 | +4.94 to +13.60 |
| TEST, nearest spelling | 25 / 41 | −4.78 | −9.50 to −0.0083 |
| TEST, bag of signs | 66 / 12 | +15.43 | +9.87 to +20.48 |

The bootstrap sampled the 45 development components and 48 test components containing an unseen word, giving each component equal weight. The registered interval for the test comparison with nearest spelling ends just below zero. Both native cohorts and the separate 48-word shortlist responses were frozen before either annotation join. The recount reread each enrolled publisher row, recovered the raw fields and reproduced every cell in the paired tables and all ten bootstrap intervals. [Result](evidence/tla_open_form_assessment/result.json) · [Shortlist release](evidence/tla_open_form_qwen/freeze.json)

## What the reader recovered

Among unseen spellings whose **lemma ID** occurred in FIT, the ordered reader recovered 88/225 on development and 98/228 on test. For IDs seen one to four times it recovered 20/98 and 30/98. For IDs seen at least five times it recovered 68/127 and 68/130. Another 105 and 103 gold IDs fell outside the FIT label inventory and remained in the primary denominator. Only five development and four test words contained a sign shape itself absent from FIT. None of these nine yielded the correct lemma. The other unseen words combined familiar signs. [Reservation](evidence/tla_open_form_assessment/reservation.json) · [Counts by stratum](evidence/tla_open_form_assessment/result.json)

| Ordered reader on unseen words | DEV (330) | TEST (331) |
|---|---:|---:|
| Exact raw transliteration | 59 | 68 |
| Exact part of speech (UPOS) | 242 | 243 |
| Exact grammatical gloss | 123 | 111 |
| Exact joint four-field analysis | 37 | 34 |
| Returned a strict German dictionary entry | 112 | 123 |
| Returned the gold ID’s stored German wording | 26 | 37 |
| Correct lemma ID with a strict German entry | 25 | 36 |

The joint analysis includes the lemma ID and all three annotation fields. Marginal field winners were scored separately from the most probable joint tuple. Across whole lines, all lemma IDs were correct on 51/253 development and 45/269 test lines. All joint analyses were correct on 24/253 and 14/269. Two different dictionary IDs can return identical German strings, and a single ID can have multiple senses. This assessment identifies edition labels and available dictionary wording. It provides no grade for choosing a contextual dictionary sense or translating a sentence. [Edition alignments](evidence/tla_open_form_assessment/alignments.jsonl.gz) · [Dictionary provenance](tla_lexical_supervision_result.md)

The first development gain over nearest spelling was Late Egyptian row 390, word slot 1. The ordered reader returned the attached lemma 70000 and its stored wording “nicht haben”. Nearest spelling returned 69560. At the first development loss, Earlier Egyptian row 3742, slot 0, nearest spelling recovered lemma 184560 and the ordered reader chose 150820. On test, the first gain was Earlier Egyptian row 2019, slot 2 (gold 852227, nearest 450518), and the first loss was row 3870, slot 1 (gold 174260, ordered 120070). The specimen manifest retains the first correct and incorrect cases and each first paired gain and loss in source order. Its source and focal keys resolve directly to original PNG archive members. [Specimen records](evidence/tla_open_form_assessment/specimens.json) · [Original pixels](evidence/tla_open_form_assessment/specimens.zip)

These modern typeset lines from the TLA Earlier and Late Egyptian premium editions had previously been used to assess sentence writers. The reader was fitted only on the frozen 12,549-line fold. The resampling units group nearby publisher rows and duplicate surfaces. The separate 2018 carrier census yielded only two eligible development and two eligible test components under its ancient-object rule. The present word-level scores therefore support an assessment on familiar source collections with unfamiliar spellings. [Source and license](tla_open_form_data_protocol.md) · [Carrier census](tla_document_partition_result.md)
