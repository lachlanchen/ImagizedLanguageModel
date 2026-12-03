# Selecting an English dictionary sense from a pictured Chinese usage

The usage-conditioned writer and the bilingual lexical baseline each selected both attached definitions for **48 of 204 development headwords**. The two systems solved 14 of the same pairs. The writer gained 34 pairs and lost 34 against lexical alignment, giving a difference of zero percentage points (paired 95% bootstrap interval −7.84 to +7.84). The registered improvement criterion failed. Free generation reproduced zero of 408 complete attached glosses. [Registration](kaikki_example_sense_assessment_protocol.md) · [Scoring receipt](evidence/visual_usage_assessment/score.json)

## Independent selections

Each headword had two different Chinese examples, two different English definitions and the same pictured candidate inventory for both examples. The model made separate choices. The producer read the development sources separately from their attachments. Evaluation opened the attachments only after authenticating all frozen answers. The independent scorer reproduced all ten measured arms from the raw pixels or their registered controls, including all head-level paired counts. It verified 1,239 distinct PNGs and 2,856 producer answers. On the first and last heads, all 12 standalone CPU CLI replies matched the freeze in the three replayed modes. [Production freeze](evidence/visual_usage_writer/freeze.json) · [Case ledger](evidence/visual_usage_assessment/scores.jsonl.gz) · [CLI replay](evidence/visual_usage_replay/receipt.json)

| Method | Correct examples / 408 | Heads with zero / one / two correct | Learned gains / losses in both-correct heads |
|---|---:|---:|---:|
| Conditional score minus head-only score | 232 | 20 / 136 / 48 | — |
| Raw conditional score | 206 | 3 / 196 / 5 | 45 / 2 |
| Trained lexical alignment | 243 | 9 / 147 / 48 | 34 / 34 |
| Other example's learned choice | 176 | 48 / 136 / 20 | 48 / 20 |
| Head-only likelihood | 204 | 0 / 204 / 0 | 48 / 0 |
| First displayed definition | 204 | 0 / 204 / 0 | 48 / 0 |
| Complete-gloss training frequency | 204 | 0 / 204 / 0 | 48 / 0 |

Subtracting the score for the headword alone raised the number of both-correct heads from five to 48. Of 68 heads for which the adjusted scores selected different answers, 48 gave both attachments in the recorded order and 20 gave the reverse. The other 136 received the same choice twice. Exchanging those independently frozen choices decreased the both-correct rate by 13.73 percentage points (paired 95% interval +6.37 to +21.57 points for original minus exchange). For reference, independent uniform choices between two options have expected individual and both-correct rates of one half and one quarter. The observed choices within a head were dependent. [Candidate scores and outputs](evidence/visual_usage_writer/emissions.json) · [Lexical comparator](kaikki_lexical_sense_protocol.md)

On average, changing the usage moved relative log likelihood toward the attached definition by 0.00393 nats per output event (paired discrimination D, 95% interval +0.00083 to +0.00707). D was positive for 116 heads, of which 68 still missed at least one sense. The other 88 had negative D. Head-only offsets cancel from this measure. A positive mean therefore gives evidence that the usage carries a directional signal, while the head-level comparison measures how often it changes both choices correctly. [Formal result and counterexample](usage_discrimination_theory.md)

## Corpus exposure and answer lengths

The study retained all 204 development heads in the prepared family-disjoint split. None of their whole headword images or whole examples repeated as training headwords or training examples, respectively. The headword string occurred inside a training usage for 160 of 204 heads. The learned selector completed 40/160 of those pairs and 8/44 of the others. Eighteen heads contained a glyph absent from the pictured training heads and usage examples. The 408 candidate slots contained 401 distinct definition images. Forty-eight distinct definitions (54 attached instances) had appeared as complete training glosses, and 13 distinct definitions had appeared as complete training translations. These counts describe this writer's 36,808-example training release. Earlier Kyoto measurements concern different sources and vocabulary exposure. [Corpus and attribution](kaikki_chinese_senses_result.md) · [Training-address recount](evidence/kaikki_chinese_senses/train_address_recount.json) · [Kyoto comparison](visual_word_sense_result.md)

Definitions ranged from two to 149 pictured cells, with a median of 26 cells or four words. The median selected length was 23 cells for the calibrated writer and 26 for lexical alignment. Without candidates, the conditioned writer returned 309 EOS stops and 99 length caps. Its 408 replies ranged from seven to 192 cells, median 23. The headword-only free writer stopped on 254 and reached the cap on 154. Neither free writer emitted a complete training gloss or exactly reproduced a complete attached definition. There were no blank free replies. [Length and stopping records](evidence/visual_usage_assessment/score.json)

## First outcomes in release order

The specimen archive contains both original examples, the complete candidate inventory, selection and free-response PNGs, authenticated transcriptions, attached indices and source locators. All 125 named specimen images matched the original archive byte for byte. These examples were selected by outcome and release order. [Specimens](evidence/visual_usage_assessment/specimens.zip)

- **First both-correct head and first gain over lexical alignment, 揆.** The writer chose “leader of the government” for 阁揆 and the Republic of China premiership for 赖揆. The two glosses overlap in meaning, and these short expressions provide little context. This example demonstrates agreement with the two dictionary attachments.
- **First failed pair, 老.** For 王老 and 老兵 the writer returned “experienced” twice. The first attachment describes the respectful use after a surname, and the second is “experienced.” Neither free answer matched the attachment.
- **First loss to lexical alignment, 家伙.** The examples ask who a fellow is and tell others to take up their gear. The writer selected the person sense twice. The lexical comparator selected the attached person and implement senses in order. No development head produced two exact free answers.

## Masked readings of free glosses and candidate senses

On the first 24 heads under the separate registered sampling hash, **zero of 48 conditioned free answers gave a complete, specific, supported English gloss**. One model reviewer judged the headword and its original Chinese example alongside each anonymous free answer. The reviewer sealed all 126 distinct cards covering the three free arms before seeing any offered definitions. With homographic Latin and Cyrillic glyphs the reviewer used the shared visible shape in English context. A second join using only the visible headword, example and answer image hashes reproduced the ballot-to-arm counts. [Free packet](evidence/visual_usage_assessment/review/F/packet.json) · [Original free ballot](evidence/visual_usage_assessment/review/F/ballot.json)

| Free answer on 48 usages | Whole supported | Possible | Incompatible | Unreadable | Both whole / 24 |
|---|---:|---:|---:|---:|---:|
| Conditioned | 0 | 1 | 21 | 26 | 0 |
| Other example's free reply | 0 | 0 | 21 | 27 | 0 |
| Headword only | 0 | 1 | 4 | 43 | 0 |

The one possible conditioned answer occurred for 即 in 天竺即今日之印度。 The reviewer recognized the copular meaning in “to be” but found that the continuation “a something” left the identifying force unspecified. The reviewer flagged unsupported assertions in 21 conditioned answers, 21 exchanged answers and four headword-only answers. No free answer received full credit as a paraphrase.

In the second phase the same reviewer judged every candidate separately against one Chinese usage, with fresh anonymous IDs and newly shuffled candidate orders. Multiple supported options and no supported options were both allowed. Of 48 dictionary attachments, 43 were supported and five were possible. There were 19 heads on which both attachments were supported. The reviewer marked 12 usages ambiguous. Exactly one option was supported on 43 usages, two on one usage and neither on four. For example, 五百匹 by itself specifies five hundred units but gives insufficient context to choose between the offered cloth measure and currency senses. [Candidate packet](evidence/visual_usage_assessment/review/C/packet.json) · [Original candidate ballot](evidence/visual_usage_assessment/review/C/ballot.json)

| Selected candidate on 48 usages | Supported | Possible | Incompatible | Both supported / 24 |
|---|---:|---:|---:|---:|
| Calibrated writer | 25 | 9 | 14 | 7 |
| Raw conditional score | 22 | 7 | 19 | 1 |
| Trained lexical alignment | 32 | 6 | 10 | 10 |
| Other example's learned choice | 19 | 10 | 19 | 4 |
| Head-only likelihood | 22 | 7 | 19 | 1 |
| First displayed definition | 23 | 7 | 18 | 1 |
| Complete-gloss training frequency | 24 | 6 | 18 | 2 |

Against lexical alignment the writer gained three and lost six heads on which both chosen senses were supported. This assessment uses one model reviewer who had previously prepared English corpora and judged masked English and historical Chinese panels. The reviewer knew the study plan, had seen the free answers before rating candidates, and received no arm identities, paired mates or attached labels in either phase. This sample measures fidelity to the visible usage under one reading. It does not supply independent human validation. The assessment organizer had previously scored the historical panels and did not cast a ballot. [Joined ballots and counts](evidence/visual_usage_assessment/review/summary.json)

## Separate vision-language comparator

A locally run quantized Qwen3-VL 8B model received the original image strips on the same 24 heads reserved for masked reading. With choices in their original order it selected both attachments on 3/24 heads and 27/48 individual examples. The calibrated writer reached 8/24 and 28/48 on this subset, and lexical alignment reached 8/24 and 31/48. Qwen gained three pairs and lost eight against each comparator. It selected the first displayed option 45 times in 48 queries. Its free text contained zero literal matches. This measures one presentation and decoding configuration on the fixed subset. Its pretraining exposure is unknown. The masked gloss reviewer did not receive these comparator outputs. [Comparator protocol](usage_qwen_reference_protocol.md) · [Separate output and score](evidence/usage_qwen_reference/score.json)

Reversing the two pictured options reduced Qwen’s both-correct count from three heads to one and individual correct from 27 to 25. It selected the first displayed option on 47/48 reversed queries. Only four queries retained the same chosen meaning across orders, and no head had two correct choices in both orders. With the same content presented as ordinary typed text, Qwen completed 16/24 heads in original order and 14/24 in reverse. Individual exact counts were 40/48 and 37/48, and 45/48 choices retained their meaning across orders. Fourteen heads were fully correct in both text orders. The large difference between presentations limits comparisons across systems, input formats and compute budgets. [Order and presentation control](evidence/usage_qwen_order/score.json)
