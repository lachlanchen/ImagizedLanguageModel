# Does choosing the next blank improve a pictured definition?

The writer that filled the most confident word position first produced **2/22 complete definitions on DEV and 9/22 on TEST**. Filling the same predicted number of words strictly left to right, with the same fitted counts, produced 2/22 and 10/22. The primary reader credited the earlier autoregressive writer on 5/22 and 11/22. Adaptive infilling missed all four registered requirements for a positive lower confidence bound. A second masked reader reached the same decision. [Registered comparison](masked_count_definition_assessment_protocol.md) · [Sealed results](evidence/masked_count_definition_assessment/result.json) · [Independent recount](evidence/masked_count_definition_assessment/recount.json)

Each split contained 24 new English word families. For 22 families per split, the source owner verified at least one standalone derivative sense in the original dictionary entry, for 23 distinct within-head senses per split. The other four families have recorded outputs and no semantic grade. Across all 24 originally enrolled in each split, the documented primary successes were 2 and 9 for infill, 2 and 10 for left-to-right and 5 and 11 for autoregressive writing. Each writer saw the derivative, its attested base, its marked affix and the first indexed WordNet definition of the base as four pictured fields. Family selection preceded the search for eligible derivative senses. [Source reservation](evidence/masked_count_definition_assessment/reservation.json) · [Publisher coverage and criteria](masked_count_definition_data_result.md)

| Split and reader | Adaptive infill | Left to right | Autoregressive |
|---|---:|---:|---:|
| DEV, primary | 2 / 10 / 10 | 2 / 11 / 9 | 5 / 9 / 8 |
| DEV, second | 2 / 11 / 9 | 2 / 12 / 8 | 5 / 9 / 8 |
| TEST, primary | 9 / 3 / 10 | 10 / 3 / 9 | 11 / 4 / 7 |
| TEST, second | 9 / 4 / 9 | 10 / 3 / 9 | 12 / 5 / 5 |

Cells give **stopped whole / partial / none** out of 22 verified families. Both canvas conditions filled every predicted slot on all 48 pages. The autoregressive writer reached EOS on 21/24 DEV and 23/24 TEST pages. Its four capped replies earned zero whole credit. Both readers used the whole, partial and none categories on their independently shuffled packets. They agreed on 47/48 distinct DEV cards and 37/41 TEST cards. Their only difference in whole credit concerned the autoregressive reply “capable of being reinstall” for *reinstallable*, graded partial by the primary reader and whole by the second. Both reviewers were models with general English knowledge and no prior role in this study. They saw the authentic derivative senses and the actual source and answer images. General pretraining exposure to public lexical material is unknown. [Card and ballot receipts](evidence/masked_count_definition_assessment/packet_seal.json) · [Per-answer judgments](evidence/masked_count_definition_assessment/judgments.jsonl.gz)

## Paired changes

| Adaptive infill against | Split | Both whole | Gain | Loss | Neither | Difference in percentage points (95% interval) |
|---|---|---:|---:|---:|---:|---:|
| Left to right | DEV | 2 | 0 | 0 | 20 | 0.0 (0.0, 0.0) |
| Left to right | TEST | 9 | 0 | 1 | 12 | −4.5 (−13.6, 0.0) |
| Autoregressive | DEV | 2 | 0 | 3 | 17 | −13.6 (−27.3, 0.0) |
| Autoregressive | TEST | 8 | 1 | 3 | 10 | −9.1 (−27.3, +9.1) |

The table uses the primary reader. The second reader agreed on the first three comparisons and found one gain and four losses against autoregressive writing on TEST, a difference of −13.6 points (95% interval −31.8 to +4.5). The intervals resample the 22 verified families in each split 10,000 times with replacement, keeping each family's replies together. The zero-width DEV interval against left-to-right reflects identical whole outcomes on every sampled family. Adaptive infilling changed the reveal order on 35/48 enrolled pages and changed the completed answer image on 17/48. Among the verified pages the completed image changed on 7/22 in each split. [Paired results](evidence/masked_count_definition_assessment/result.json) · [Recount from original answer images and votes](evidence/masked_count_definition_assessment/recount.json)

## What changed in the answers

The sole TEST loss to the matched left-to-right writer was *walkwayed*. Both readers graded “filled with walkway” partial and “having a walkway” whole. The former overstates what the presence of a walkway implies. Neither reader found an infill-only whole answer against the matched writer on either split. [Source-ordered specimens](evidence/masked_count_definition_assessment/specimens.json)

On *overdoubting*, the adaptive answer “doubting excessively” expressed the distinguishing degree. The autoregressive reply “marked by or given to doubt” omitted it. This was the only infill-only whole answer against that writer. The first losses against autoregressive writing were *gustativeness* on DEV (“the quality of or supple” versus “the quality of being gustative”) and *convenership* on TEST (“the member of convener” versus “the position of convener”). Both readers credited the autoregressive reply in each case. The first adaptive successes in source order were *stoupful* (“the quantity contained in an stoup”) and *undeterredness* (“the quality of being undeterred”). The records link each example to the original PNG by its SHA-256 filename. [Examples and native image addresses](evidence/masked_count_definition_assessment/specimens.json) · [Original source and output PNGs](evidence/masked_count_definition/pixels.zip)

All 11 credited infill answers combined words into strings absent from the complete eligible training definitions, and none copied an entire visible source field or matched an authenticated derivative reference verbatim. Ten of the 11 used a word absent from the eligible training definitions. In every case that word was visible on the supplied page. Across all 44 verified infill answers, one reproduced a complete training definition and earned zero whole credit. The autoregressive writer copied the complete base definition on 12/44 verified pages and earned zero whole credits on those copies. These counts distinguish reuse of supplied words from the ability to express their relation in a definition. [Per-source word and wording checks](evidence/masked_count_definition_assessment/scores.jsonl.gz)

English Wiktionary contributors supplied the derivative senses through Kaikki/Wiktextract. Princeton WordNet 3.0 supplied the base definitions. The quoted replies above are model outputs. The coverage ledger identifies the editions, original entry addresses and licences. [Source attribution](masked_count_definition_data_result.md) · [WordNet notice](evidence/affix_definition_data/WORDNET-LICENSE.txt)
