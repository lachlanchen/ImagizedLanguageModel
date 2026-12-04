# Additional source sentences for glossary-assisted Egyptian translation

The original held components supply **730 additional distinct Egyptian sentence images**. Development has 359 sources from 63 components, and test has 371 from 64. None shares a complete Egyptian or German surface with the 12,712 training rows, the 128 previously assessed inputs and their alternatives, or the opposite new split. These checks cover native glyph sequences and normalized text. [Registered selection](tla_glossary_translation_data_protocol.md) · [Preparation receipt](evidence/tla_glossary_translation_data/preparation.json)

| Selection and original links | Development | Test |
|---|---:|---:|
| Raw rows in the 64 earlier components | 592 | 574 |
| Rows passing the original rendering and attachment rules | 428 | 439 |
| Distinct eligible Egyptian surfaces | 425 | 436 |
| Previously assessed Egyptian surfaces excluded | 64 | 64 |
| Additional sources excluded by an old German translation | 2 | 1 |
| **New Egyptian sources** | **359** | **371** |
| Earlier / Late Egyptian sources | 56 / 303 | 58 / 313 |
| Original rows linked to the new sources | 362 | 373 |
| Distinct source–German-translation pairs | 360 | 372 |
| Distinct German surfaces | 356 | 369 |

One source per split has multiple distinct attested translations. Four German surfaces in development and three in test genuinely attach to more than one new source within the same split. Every original link is retained privately, including repeated links to the same surface. Each source’s earliest publisher row supplies its public ID. [Development PNGs](evidence/tla_glossary_translation_data/dev.sources.zip) · [Test PNGs](evidence/tla_glossary_translation_data/test.sources.zip)

A separate implementation reconstructed the component graph from the publisher files and recovered every eligible source in the released order. It reproduced all 730 PNGs and both private reference-ledger SHA-256 digests using the 735 original row links. The first preparation also reproduced the old reference ledgers before applying the exclusions. [Recount receipt](evidence/tla_glossary_translation_data/independent_recount.json) · [Recount code](../scripts/etym/recount_tla_glossary_translation.py)

The earlier source-structure study surveyed all 16,379 publisher rows. Its modulo-five word-boundary, part-of-speech and lemma analyses included 76 of the 359 new development representatives and 69 of the 371 new test representatives. All 127 represented components had another source assessed in the earlier translation study. The components derive from contiguous release blocks and complete duplicate surfaces. The corpus lacks ancient document IDs. This release therefore measures further sentence surfaces within previously assessed components. [Prior exposure and component definition](tla_translation_data_result.md)

Use `scripts.etym.tla_glossary_translation_data.inputs("dev")` or `inputs("test")` for the original source ID, component, edition, row, source reading, native PNG and ordered glyph keys. The separate `references(split, freeze_path=..., freeze_sha256=...)` verifies the external digest, preparation binding and both splits’ emission ledgers and pixel archives. Its `.alternatives` deduplicates physical translations within source and `.entries` retains all publisher records and literal German readings. The assessor verifies the separate native comparison release before joining these references. The release includes source data and corpus checks only. [API](../scripts/etym/tla_glossary_translation_data.py) · [Development source addresses](evidence/tla_glossary_translation_data/dev.sources.jsonl.gz) · [Test source addresses](evidence/tla_glossary_translation_data/test.sources.jsonl.gz)

The TLA Earlier Egyptian v18 and Late Egyptian v19 editions and these rendered derivatives retain CC BY-SA 4.0. Tonio Sebastian Richter and Daniel A. Werning edited the releases for the Berlin-Brandenburg Academy of Sciences and Humanities, and Hans-Werner Fischer-Elfert and Peter Dils for the Saxon Academy of Sciences and Humanities in Leipzig. The edition cards credit the contributors. [Earlier Egyptian](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium) · [Late Egyptian](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-late_egyptian-v19-premium) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
