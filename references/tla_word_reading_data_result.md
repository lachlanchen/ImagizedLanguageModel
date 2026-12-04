# Training and source images for the contextual Egyptian word reader

The inner training release contains 64,522 pictured words in 12,549 lines from 63 components. Assessment covers 1,135 word occurrences in 163 lines from 24 other components. Both folds come from the earlier TLA training release, whose annotations were public during lexical qualification. The new reader’s training API opens only the admitted inner training data. The two folds share zero components, complete Egyptian lines, rendered line images or complete German target sequences. There are 9,600 distinct training line images and 162 distinct assessment line images. Individual word forms can recur across folds. [Registration](tla_word_reading_data_protocol.md) · [Independent component reservation](evidence/tla_word_reading_assessment/reservation.json) · [Preparation receipt](evidence/tla_word_reading_data/preparation.json)

The independent recount scanned every 32×32 cell of all 12,712 line PNGs and compared all 65,657 contiguous crops with the word images returned by the loaders. It recovered every training lemma ID, citation form, transliteration, part of speech and grammatical gloss at the corresponding original publisher position. It verified the raw evidence records for all 6,265 admitted dictionary IDs against the previously checked lexical release. The recount also restricted data-file access separately while exercising each loader. The training call read the fit rows, fit tile bank, registration and receipt. Dictionary lookup read the fit dictionary. The assessment source call read the source manifest, source archive, registration and receipt. [Independent recount](evidence/tla_word_reading_data/independent_recount.json) · [Recount code](../scripts/etym/recount_tla_word_reading_data.py) · [Publisher record checks](evidence/tla_lexical_supervision_recount.json)

| Dictionary status for an inner-training lemma ID | IDs |
|---|---:|
| German lexical wording | 3,392 |
| Multiple lexical wordings or differing editions | 1,896 |
| Grammatical description | 82 |
| Other editorial description | 290 |
| Uncertain | 180 |
| Missing German entry or wording | 425 |

Each dictionary record preserves its edition, source record address and original wording. The ambiguity flag enumerates lexical alternatives and edition differences. Determining which sense a particular occurrence expresses needs separate evidence. The corpus supplies scholarly word divisions as white cells in the native strips. [Lexical criteria, upstream editions and attribution](tla_lexical_supervision_result.md)

Import `scripts.etym.tla_word_reading_data`. `train()` yields the line ID, component, native line PNG and ordered annotated training words. For each word, `.png` is the native crop, `.position` counts nonempty words, `.word` is the original slot, and `[start,end)` counts physical cells including spaces. `dictionary()` returns records indexed by inner-training lemma ID. `inputs()` returns the same line and crop geometry for assessment with only the visible glyph keys and addresses. The assessor’s `references(freeze_path=..., freeze_sha256=...)` verifies the independent reservation and data bindings and both emission files before joining the separately stored labels. [Data API](../scripts/etym/tla_word_reading_data.py) · [Downloadable source PNG archive](evidence/tla_word_reading_data/held.sources.zip)

The sentences and dictionary derivatives retain the TLA credits and CC BY-SA 4.0 license. The dictionary releases come from the Berlin-Brandenburg Academy of Sciences and Humanities and the Saxon Academy of Sciences and Humanities in Leipzig. The source preparation records the sentence editions, contributing editors, omission criteria and font. [Sentence provenance](tla_translation_data_result.md) · [Dictionary provenance and editors](tla_lexical_supervision_result.md) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
