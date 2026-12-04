# Egyptian source cohorts for the native phrase writer

Removing all 32 components used in the previous glossary panel excluded 208 Egyptian lines. The new native evaluation has **253 development lines in 47 components and 269 test lines in 48 components**. The respective 24-source review panels use one source per component. Component and source ranks use only the registered hashes of their IDs. The resulting order and every source PNG match the independent reservation. [Selection rule](tla_phrase_translation_data_protocol.md) · [Source release](evidence/tla_phrase_translation_data/preparation.json) · [Independent reservation](evidence/tla_phrase_assessment/reservation.json)

| Cohort | Earlier Egyptian | Late Egyptian | Total | In earlier detailed structural analysis |
|---|---:|---:|---:|---:|
| All development sources | 35 | 218 | 253 | 55 |
| Development review panel | 2 | 22 | 24 | 7 |
| All test sources | 51 | 218 | 269 | 51 |
| Test review panel | 4 | 20 | 24 | 4 |

The preparation reread the Egyptian first field at the publisher address, rendered it and compared both the glyph order and actual PNG bytes for all 730 upstream source images. The data preserve the original 12,712 training pairs, with zero complete Egyptian input overlaps. A previous structure study surveyed the entire source corpus. All newly retained components had another line in the earlier 128-sentence assessment. These panels measure additional written sentences within previously assessed components, with the publisher’s word divisions visible. Each source manifest points to the original PNG archive and member, avoiding a second image bank. [Development source addresses](evidence/tla_phrase_translation_data/dev.sources.jsonl.gz) · [Test source addresses](evidence/tla_phrase_translation_data/test.sources.jsonl.gz) · [Underlying PNGs and attribution](tla_glossary_translation_data_result.md)

Import `scripts.etym.tla_phrase_translation_data`. `inputs(split)` streams all retained lines in corpus order, while `panel_inputs(split)` streams the 24 review cases in component-hash order. Each has an original row ID, component, corpus, source reading, nested physical glyph keys and native PNG. `train()` and `train_palette()` use the original FIT release. The private `references(split, freeze_path=..., freeze_sha256=..., relay_path=..., relay_sha256=...)` accessor checks both new releases, their respective source orders and answer PNGs before returning genuine alternative records. The training and source-only accessors read neither the new references nor the previous 32 reviewed answers. [Data API](../scripts/etym/tla_phrase_translation_data.py) · [Corpus editions and CC BY-SA 4.0 credits](tla_translation_data_result.md)
