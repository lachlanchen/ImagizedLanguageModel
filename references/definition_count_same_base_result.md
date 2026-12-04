# Two meanings for the same base

For *argument* and *arguer*, both pictured pages give *argue* as the base and display the same base definition. Given two definitions, the count writer assigned the one describing evidence to *argument* and the one describing a person to *arguer*. The original assignment was 10.49 bits more probable than the exchange. The word “someone” contributed 3.08 bits in favour of this assignment, conditional on the words preceding it. For *antitypic* and *typical*, the same rule preferred the exchange by 1.63 bits. These are the first correct and first incorrect development decisions in source order. [Original correct example and word scores](../models/definition_count_writer/examples/same-base/dev-correct) · [Original error](../models/definition_count_writer/examples/same-base/dev-wrong)

The ordered count writer assigned both complete definitions correctly in 172 of 212 pairs, with three ties and 37 errors. All pairs share the base and the complete base gloss. Each belongs to a different family. The same code that reads the model's output words scored both candidate definitions through their final EOS. One pair per family was selected by hash before comparing meanings. For 22 of the 234 selected pairs, one first sense was also an attested alternative for the other source. These were marked ambiguous and kept in the ledger. This exploratory measurement uses the previously scored internal development and test folds. [Registration](definition_count_same_base_protocol.md) · [Pair-level scores and original image addresses](evidence/definition_count_same_base/pairs.jsonl.gz)

| Input or decision rule | DEV correct / tied / wrong (109) | TEST correct / tied / wrong (103) |
|---|---:|---:|
| Ordered base definition | 91 / 3 / 15 | 81 / 0 / 22 |
| Sorted base-definition words | 89 / 3 / 17 | 77 / 0 / 26 |
| Head, base and affix only | 89 / 3 / 17 | 82 / 0 / 21 |
| Head rows exchanged | 90 / 3 / 16 | 83 / 0 / 20 |
| Affix rows exchanged | 16 / 3 / 90 | 20 / 0 / 83 |
| Exact source–definition word overlap | 2 / 106 / 1 | 3 / 94 / 6 |

Word overlap gave equal scores to both assignments on 200 pairs. On those pairs the ordered writer still identified 166 correctly, tied on three and missed 31. Exchanging just the affix usually reversed its preference. With the same base and gloss, exchanging heads and exchanging affixes produce the same two inconsistent pages in opposite order. An independent recount verified this row reversal in all 212 score matrices. The two exchange rows therefore describe one synthetic contrast. The writer's output distribution depends strongly on the affix, which can cue definitions of persons, properties and other classes. The simpler model that omitted the base gloss also scored 171/212. Neither assignment measure tests whether the writer can invent the appropriate definition without candidates. [Native scores](evidence/definition_count_same_base/result.json) · [Independent pixel and score recount](evidence/definition_count_loss_recount/same_base.json) · [Free definition assessment](definition_count_assessment_result.md)

In test, the first correct assignment separated *starkly* and *starkness*. The first error exchanged *emplace* and *placer*. All four selected examples include the two native source pages, the target strips, their complete likelihoods and the contribution from each observed word and EOS. To reproduce one from the repository root, run the following command. Positive contributions favour the displayed assignment. A null final word denotes EOS. [Test success](../models/definition_count_writer/examples/same-base/test-correct) · [Test failure](../models/definition_count_writer/examples/same-base/test-wrong)

```bash
d=models/definition_count_writer/examples/same-base/dev-correct
python -m scripts.match_count_definitions --explain \
  --sources "$d/source-1.png" "$d/source-2.png" \
  --definitions "$d/definition-1.png" "$d/definition-2.png"
```
