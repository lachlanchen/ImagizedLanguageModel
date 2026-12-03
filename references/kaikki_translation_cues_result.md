# English translation cues for Chinese sense planning

**177 pictured TRAIN headwords supplied a distinguishing English word on each side of a same-head sense contrast. On 21 of 24 fixed sampled heads, a masked reviewer confirmed a registered cue for both meanings.** Both results clear the prespecified thresholds of 128 heads and 20 reviewed pairs. This qualifies the data for a future comparison in which a writer learns to predict a content-word cue from the Chinese example and headword. The English translation supplied the training label. Prediction from Chinese pixels remains unmeasured. [Registration](kaikki_translation_cues_protocol.md) · [Census](evidence/kaikki_translation_cues/census.json) · [Sealed quality join](evidence/kaikki_translation_cues/quality.json)

| TRAIN coverage | Count |
|---|---:|
| Example–gloss links with a translation | 36,081 of 36,808 |
| Translated links with an admitted word in their own gloss | 5,116 |
| Heads with two translated, example-backed glosses | 1,870 |
| Distinct-usage, distinct-gloss row pairs on the same pictured head | 137,098 |
| Pairs with an exclusive gloss–translation word on zero / one / both sides | 106,694 / 28,314 / **2,090** |
| Distinct participating links / within-head gloss pairs | 968 / 476 |
| Pictured heads / preparation variant families with a two-sided pair | 177 / 171 |

Across the 2,090 qualifying pairs, the words in each gloss and its own translation were absent from both opposing fields. Of 4,180 pair sides, 4,128 supplied one admitted cue and 52 supplied two. There were 313 distinct cue words. Reused links share the same original ink and source address; the 2,090 row pairs are dependent. An independent recount matched every qualifying pair ID and verified opposite-side absence in the original English text. [Pairs and their cues](evidence/kaikki_translation_cues/pairs.jsonl.gz) · [Raw recount](evidence/kaikki_translation_cues/raw_recount.json)

## What the fixed examples show

The first head by the registered hash was **挺**. In 我挺不住了。, *endure* occurs in both the definition and “I can no longer endure this.” In 挺下來個餅乾, *left* links the remaining biscuits to the sense of being left behind. For the second head, **食**, the words *embezzle* in 食鐳 and *drink* in 食烧酒 distinguish the financial and drinking senses. All 24 fixed specimens retain the original word images, source readings and contributor attribution. [Masked specimens](evidence/kaikki_translation_cues/blind/packet.json) · [Specimen PNGs](evidence/kaikki_translation_cues/blind/images.zip) · [Wiktionary contributors for 挺](https://en.wiktionary.org/w/index.php?title=%E6%8C%BA&action=history) · [Wiktionary contributors for 食](https://en.wiktionary.org/w/index.php?title=%E9%A3%9F&action=history)

The reviewer selected the attached definition on all 48 usages, judged a cue distinguishing on 47, and named a registered exclusive word on 46. All three requirements held on 45 usages and both members of 21 heads. One failure illustrates an incidental match. In 火舌爁一下。, *fire* names the subject of the glimmering action; it does not express what 爁 contributes. On 還 and 吃 the reviewer identified both senses but named *surprisingly* and *stammer* where the registered word sets required *quite* and *stutter*. The single reviewer was a model with prior programmatic access to TRAIN for lexical fitting and familiarity with a separate development prefix analysis. The reviewer read the Chinese inputs, translations and candidate senses without attachments, computed cues or case scores. [Original ballot](evidence/kaikki_translation_cues/blind/ballot.json) · [Fixed head ranks and witness sets](evidence/kaikki_translation_cues/sample_key.jsonl.gz)

## Scope of the word count

The preregistered rule discards a whole letter run when a pictured tile has more than one possible lowercase reading in TRAIN English. Six Latin letters shared pixels with Cyrillic letters in this font, including lowercase *a*, *c*, *o* and *p*. This excludes many otherwise ordinary words. A subsequent transcript-only count yielded 26,391 row pairs on 985 pictured heads. Those additional pairs rely on access to source characters and were outside the registered quality sample. [Recount implementation](../scripts/etym/recount_kaikki_translation_cues.py)

The release preserves all 2,133 distinct head, example, gloss and translation PNGs for the 968 participating links. Each link carries its original JSONL line, sense and example indices, entry URL, and half-open tile ranges in both English fields. The verification pass decoded each PNG and checked 2,026 word-span occurrences against TRAIN. The images and text are adapted from English Wiktionary contributors via Kaikki under CC BY-SA 4.0. The study used one CPU core and accessed TRAIN alone. [Full PNG archive](evidence/kaikki_translation_cues/images.zip) · [Addresses and word spans](evidence/kaikki_translation_cues/addresses.jsonl.gz) · [Corpus attribution](kaikki_chinese_senses_result.md)
