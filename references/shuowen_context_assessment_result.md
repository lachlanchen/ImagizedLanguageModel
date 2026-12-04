# Matching Xu’s openings to seal photographs and quotations

Adding an ordered quotation to a seal photograph lowered assignment accuracy on TEST. The reader correctly assigned both supplied openings in 13 of 20 family pairs. The same estimator using the photograph alone scored 17 of 20. The paired difference was −20 percentage points (95% bootstrap interval −40 to −5). Neither split met the requirement for an improvement over both the photograph alone and an exchanged quotation. All 40 development families and 41 test families contributed free answers. The final unpaired test family contributed to the free-answer assessment. [Protocol](shuowen_context_assessment_protocol.md) · [Reservation](evidence/shuowen_context_assessment/reservation.json) · [Full numerical results](evidence/shuowen_context_assessment/numerical.json)

| Input or comparator | DEV correct / tied / wrong | TEST correct / tied / wrong |
|---|---:|---:|
| Photograph and ordered quotation | 16 / 1 / 3 | 13 / 0 / 7 |
| Photograph and unordered quotation glyphs | 15 / 1 / 4 | 13 / 0 / 7 |
| Photograph alone | 17 / 1 / 2 | 17 / 0 / 3 |
| Photograph with the next family’s quotation | 16 / 1 / 3 | 15 / 0 / 5 |
| Quotation alone | 10 / 2 / 8 | 9 / 4 / 7 |
| Visible glyph overlap | 6 / 13 / 1 | 6 / 14 / 0 |
| Archived whole-opening template model | 3 / 17 / 0 | 4 / 16 / 0 |

Each decision compares the sum of two negative log-base-two probabilities for the attested assignment with the sum for the exchanged assignment. Ties earn half a point. On DEV the ordered reader lost one pair relative to the photograph alone (−5 points, interval −15 to 0) and agreed with exchanged quotation on every pair (0 points, interval 0 to 0). On TEST it lost two pairs relative to exchanged quotation (−10 points, interval −25 to 0). No primary pair improved over either of those controls. All four template probabilities were positive for only three DEV and four TEST pairs. A scalar calculation from the integer counts reproduced all 1,260 individual costs across the five new arms and both pairing schemes to within 3.64 × 10⁻¹² bits, including all four primary intervals. [Per-source, per-candidate costs for every pair](evidence/shuowen_context_assessment/pairs.jsonl.gz) · [Recount](evidence/shuowen_context_assessment/recount.json)

Within attested radicals, the ordered reader scored 2/10 DEV and 9/13 TEST, compared with 3/10 and 10/13 for the photograph alone, and 4/10 and 10/13 with exchanged quotations. The deterministic pairing retained 20 of 40 DEV families and 26 of 41 TEST families with different openings. Two DEV quotations had identical FIT strips. The ordered reader correctly assigned their two pairs; on the other 18 it had 14 correct, one tied and three wrong. TEST had no such overlap. These previously assessed dictionary families received a new input consisting of a modern typesetting of a historically attributed quotation, with one head character masked. [Source qualification and prior exposure](shuowen_usage_source_result.md) · [Quotation images](evidence/shuowen_usage_data/contexts.zip)

All 81 reference openings could be rendered. Of 77 DEV and 74 TEST body-glyph positions, 12 per split had ink absent from the 2,967-glyph FIT body inventory (11 distinct DEV glyphs and 12 TEST glyphs). Those positions retained the registered 8,202-bit cost in every conditional score. Thirty DEV and 28 TEST targets had full wording absent from FIT. The ordered reader returned a naturally completed opening for every family and matched one DEV and zero TEST targets exactly, including PNG bytes. Its one exact response, 好也 for 𡚾, had appeared in FIT. Twelve DEV and three TEST ordered outputs used whole wording absent from FIT. [All exact, novelty and stop records](evidence/shuowen_context_assessment/exact.jsonl.gz)

The first correctly assigned DEV pair was 袢 and 利. The supplied openings were 無色也 and 銛也; the corresponding free answers were 分也 and 藏也. On the first misassigned TEST pair, 蔦 and 售, the supplied openings were 寄生也 and 賣去手也, and the free answers were 艸也 and 小也. The specimen index gives the edition entry, original photograph, masked quotation, reference strip and returned strip for the first hits and misses in the registered orders. [Original pixels and specimen addresses](evidence/shuowen_context_assessment/numerical_specimens.json)

## What the free answers meant

Two independently masked model readers judged the free answers against the photographed head, masked quotation, correct headword, recorded opening and full Xu entry. The panel contained 16 independently reserved families per split, all outside the previous 48-family radical review. Both readers awarded the ordered model **zero complete meanings on DEV and zero on TEST**. They agreed on complete credit for all 83 distinct source–reply cards and on the three-way whole, partial or none judgment for 81/83 (κ = 0.878). Both disclosed general Chinese-language and project familiarity. Neither had previously reviewed the assigned cases; exposure to published dictionaries during pretraining is unknown. [Ballots, agreement and all paired cells](evidence/shuowen_context_assessment/result.json) · [Individual reasons](evidence/shuowen_context_assessment/judgments.jsonl.gz)

| Free answer | Stopped whole, DEV / TEST, both readers | Partial, DEV / TEST, first reader | Partial, DEV / TEST, second reader |
|---|---:|---:|---:|
| Photograph and ordered quotation | 0 / 0 | 0 / 3 | 0 / 2 |
| Photograph alone | 1 / 1 | 0 / 4 | 0 / 3 |
| Photograph and exchanged quotation | 0 / 1 | 1 / 3 | 2 / 2 |
| Archived radical writer | 1 / 0 | 0 / 5 | 0 / 4 |

All credited complete answers used wording seen in FIT. For 副 the recorded opening was 判也. Both readers accepted the image-only and archived answer 斷也 as conveying the sense of division. The ordered answer 嘗也 introduced a different sense. For 𤈦 the opening was 火也, “fire.” The photograph alone and the exchanged quotation both yielded 火也; the genuine quotation yielded 水也, “water.” These are the first paired losses in panel order. The ordered model had no gains in complete meanings. [First paired gains and losses, including empty sets](evidence/shuowen_context_assessment/examples.json)

Original JPEGs come from Kyoto University’s 1873 Chen Changzhi edition, collected by the National Institute of Japanese Literature and processed by CODH and the International Institute for Digital Humanities under CC BY-SA 4.0. The transcription credits Xu Shen and the revision by Xu Xuan and colleagues. The quotation, reference and answer strips use modern type. [Publication addresses, attribution and licenses](shuowen_codh_source_result.md)
