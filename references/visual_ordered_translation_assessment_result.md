# Reconstructing pictured English and translating pictured Mandarin

Two masked model reviewers credited the ordered writer with **0/32 complete translations** on a preregistered sample of fresh Mandarin sources. Each earlier writer earned **1/32**, on the same source. The ordered writer also reproduced none of the attached English translations from Chinese alone across the full 128-source cohort. When given the English target image itself, its codec reconstructed 130 of 142 translations exactly, covering 116 of the 128 sources. [Registered assessment](visual_ordered_translation_assessment_protocol.md) · [Full numeric results](evidence/visual_ordered_translation_assessment/scores.json)

## Chinese-input writing

Each source had one or more credited, directly linked English translations. The new writer saw only the Chinese image at inference. It predicted successive 64-coordinate blocks, wrote up to four glyphs from each block and fed the emitted glyphs back for the next block. The old free writer and old hybrid ran on the same sources. The exchange control used the next source's frozen ordered response. [Writer protocol](visual_block_translation_protocol.md) · [Frozen source-only release](evidence/visual_ordered_translation/freeze.json)

| External response | Exact out of 128 | EOS | Reached 192-cell cap | Verbatim fit wording |
|---|---:|---:|---:|---:|
| Ordered | 0 | 99 | 29 | 0 |
| Earlier genuine free | 0 | 114 | 14 | 1 |
| Earlier hybrid | 0 | 127 | 1 | 46 |
| Exchanged ordered | 0 | 99 | 29 | 0 |

All 512 answers were nonempty. Each arm produced 128 distinct native sequences. A valid English paraphrase can differ from every attached translation, so the primary endpoint used independent masked judgments. [All external cases](evidence/visual_ordered_translation_assessment/external.jsonl.gz)

## Masked meaning on 32 sources

The 32 components were selected by source-only hash before fitting. Each reviewer received 128 anonymous cards in independent order, each showing a single Chinese source and one complete visible response. A stopped-whole credit required a grammatical English rendering that preserved the core proposition and its specific details without a material addition or omission. Each original ballot was sealed before either was joined to the arm identities. [Source reservation](evidence/visual_ordered_translation_assessment/reservation.json) · [Ballots, paired tables and agreement](evidence/visual_ordered_translation_assessment/meaning.json)

| Response | Stopped whole, primary / second | Any substantive source content, primary / second |
|---|---:|---:|
| Ordered | 0 / 0 | 4 / 3 |
| Earlier genuine free | 1 / 1 | 24 / 26 |
| Earlier hybrid | 1 / 1 | 22 / 24 |
| Exchanged ordered | 0 / 0 | 0 / 0 |

Both reviewers found zero gains, one loss, zero joint successes and 31 joint misses for the ordered writer against each earlier writer. The difference was −3.125 percentage points (paired 95% bootstrap interval −9.375 to 0). Against exchanged input there were 32 joint misses, giving zero difference and interval [0, 0]. The requirement for positive net gains against all three controls failed. Readers agreed on whole meaning for all 128 cards (κ = 1.00) and on partial content for 121 of 128 (κ = 0.89). [Independent pixel and ballot recount](evidence/visual_ordered_translation_assessment/recount.json)

The first and only paired loss was **我明天不在家。** The earlier free writer produced “I won't be at home tomorrow.” and the hybrid produced “I won't be home tomorrow.” Both readers credited both translations. Neither wording appeared verbatim among the fit translations or matched the attached reference. The ordered writer produced “I m not eo donnrcooc wocc womk romerrow.” All four responses reached EOS. The source is Tatoeba sentence 6471020 by xjjAstrus, under CC BY 2.0 France. The archive contains the original pixels for both registered comparisons. [First-loss specimens](evidence/visual_ordered_translation_assessment/specimens.zip) · [Source credits](evidence/fresh_translation_sources/source_credits.jsonl)

## English-input reconstruction

After both Chinese-only releases were authenticated, the frozen English encoder received each original English image. The encoder included the terminal event and padded its last four-position block. The motor received only the resulting codes. A separate calculation read every position of every supplied block, stopping at predicted EOS, cap or exhaustion, and reproduced the saved pixels and stop for every attachment. The quantity of supplied English code blocks itself carries length information. [Codec procedure](visual_block_translation_protocol.md) · [Native scorer](../scripts/score_visual_ordered_translation.py)

Every external attachment used drawable English glyphs. Three targets exceeded the 192-cell limit. All three were capped. Of 139 within the length limit, 130 reconstructed exactly. On the first source in release order, 我就要份牛排。, the English codec reproduced “I will take the beefsteak.” and stopped. The ordered writer, given the Mandarin source, emitted “I'il dere coedir” and stopped. Source and translation are Tatoeba sentences 6404955 and 6404956 by Lemmih, under CC BY 2.0 France. The first source with no exact reconstruction had the attached English “Juan is 35 years old today.” The codec wrote “Juan is 35 tears old today.” and stopped. These examples follow release order. [Native Chinese-conditioned PNGs](evidence/visual_ordered_translation/pixels.zip) · [Source attribution](evidence/fresh_translation_sources/source_credits.jsonl)

On the **previously assessed 256** sources, the codec reconstructed 262 of 271 English alternatives, covering 247 sources. All 143 Tatoeba alternatives and 119 of 128 Kaikki alternatives were exact. Chinese-only exact counts were 0 ordered, 3 earlier free, 2 earlier hybrid and 0 exchanged. The ordered writer stopped at EOS on 243 and reached the cap on 13. No additional meaning votes were collected on this population. [Internal ledger](evidence/visual_ordered_translation_assessment/internal.jsonl.gz)

The external roster excludes components matching the enumerated project data and samples across source-length quartiles. All 128 sources come from one public corpus, and external pretraining exposure is unknown. The primary reviewer had graded earlier translation and gloss panels and contributed a conditional proof about this architecture. The second had graded an earlier translation panel and two gloss panels. Both used the source, anonymous output and verified readings without English references. The numeric and model-review results measure these fixed sources and frozen writers. [Cohort and exclusions](fresh_translation_sources_result.md) · [Primary disclosure](evidence/visual_ordered_translation_assessment/review/primary/ballot.json) · [Secondary disclosure](evidence/visual_ordered_translation_assessment/review/secondary/ballot.json)
