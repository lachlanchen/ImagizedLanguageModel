# Unseen Egyptian spellings in the reserved sentence images

Of 3,239 pictured word occurrences, 661 have an entire spelling absent from FIT. Only nine of these contain an individual sign image absent from FIT. Thus 652 occurrences test a new ordering or combination of previously pictured signs. Each word remains at its original address in the sentence. [Preparation receipt](evidence/tla_open_form_data/preparation.json) · [Source-only registration](tla_open_form_data_protocol.md)

| Source coverage | DEV | TEST |
|---|---:|---:|
| Lines / components | 253 / 47 | 269 / 48 |
| Word occurrences | 1,514 | 1,725 |
| Unseen full spelling | 330 | 331 |
| Distinct unseen full spellings | 323 | 327 |
| Unseen spelling containing an unfamiliar sign | 5 | 4 |

The original FIT comprises 64,522 words in 12,549 lines, 13,144 different native spellings and 6,265 edition lemma IDs. There are 15,032 distinct spelling–lemma associations and 12,896 distinct four-field analyses. Of the lemma IDs, 2,729 have multiple pictured spellings, accounting for 57,958 FIT occurrences. Conversely, 1,109 distinct spellings occur with multiple IDs, covering 38,327 occurrences. These counts measure the available supervision. The corresponding held readings remain behind the joint output-release check. [FIT counts and multiplicities](evidence/tla_open_form_data/preparation.json) · [Original FIT projection](evidence/tla_word_reading_data/preparation.json)

All 13,071 FIT and reserved source records were located in their original publisher files and rendered to the same native sequences. The released word rosters refer to the existing line PNGs and add precise cell spans, crop hashes, FIT novelty and original byte addresses. A second traversal matched every line, word, crop, novelty decision and new-sign count against the independently reserved assessment. Under the earlier whole-sentence comparison, both source and German-target overlap with the larger 12,712-row training set were zero. These lines have already been used in translation experiments. The release's row groups do not establish independence between ancient artifacts. [Independent source replay](evidence/tla_open_form_data/source_replay.json) · [Earlier overlap audit](evidence/tla_phrase_translation_data/postfreeze_overlap.json)

Use `scripts.etym.tla_open_form_data.train()` for the original FIT and `inputs("dev")` or `inputs("test")` for the preserved PNGs and addressed words. The separate `references(split, freeze_path=..., freeze_sha256=...)` iterator verifies both new output ledgers and the source and focal images before decoding original linguistic fields. Each position retains its source slot even when an assessment label cannot be aligned. [Loader](../scripts/etym/tla_open_form_data.py) · [Guard and alignment fixtures](../tests/test_tla_open_form_data.py)

The Earlier Egyptian v18 premium and Late Egyptian v19 premium editions and their native derivatives are CC BY-SA 4.0. The editions are credited to Tonio Sebastian Richter and Daniel A. Werning for Berlin-Brandenburg and Hans-Werner Fischer-Elfert and Peter Dils for Saxony. The dataset cards provide contributing annotator credits. [Earlier Egyptian](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium) · [Late Egyptian](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-late_egyptian-v19-premium) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
