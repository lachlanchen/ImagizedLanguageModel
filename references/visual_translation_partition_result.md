# A 256-source Chinese–English translation panel within TRAIN

The partition reserves **128 Tatoeba and 128 English Wiktionary Chinese sources** from distinct connected components. The remaining **59,898 bilingual pairs** supply 31,181 Tatoeba and 28,717 Wiktionary fit links. The split shares zero exact Chinese strips, English strips, English translation-vector indices or domain-qualified source components between fit and reservation. [Registered selection](visual_translation_partition_protocol.md) · [Partition receipt](evidence/visual_translation_partition/partition.json) · [Independent recount](evidence/visual_translation_partition/recount.json)

| | Tatoeba | Wiktionary via Kaikki | Total |
|---|---:|---:|---:|
| Original TRAIN links | 31,330 | 29,322 | 60,652 |
| Fit links | 31,181 | 28,717 | 59,898 |
| All links in reserved components | 149 | 605 | 754 |
| Selected Chinese sources | 128 | 128 | 256 |
| Attested translations for selected sources | 143 | 128 | 271 |

The transitive closure yielded 31,601 components, including 95 spanning both domains. The hash selection chose 256 single-domain components. All 271 attached translations survive in upstream order. Of the 256 sources, 244 have one translation, ten have two, one has three and one has four. The remaining 483 links in reserved components have other Chinese sources. They stay outside fit. [Source roster](evidence/visual_translation_partition/sources.jsonl) · [Original Chinese PNGs](evidence/visual_translation_partition/sources.zip) · [Per-image attribution and licenses](evidence/visual_translation_partition/ATTRIBUTION.md)

The fit contains 55,671 distinct Chinese strips. Alternatives for the same strip have a combined weight of one. A separate graph traversal reconstructed every choice and verified all 256 PNGs. It replayed 59,898 fit image pairs as native tile hashes, compared every retrieved float32 teacher vector to its sealed digest, and recovered all 271 ordered reference links and their full attachment checksum. The fit reader rejected all 754 reserved row IDs. [Lookup and optical recount](evidence/visual_translation_partition/recount.json) · [Recount code](../scripts/etym/recount_visual_translation_partition.py)

One normalized Chinese string and two normalized English strings occur across fit and the complete reservation. Among the 256 selected sources, **zero** Chinese inputs match fit after normalization and **one** query has a translation whose normalized English matches fit. One query also has an upstream component identifier appearing in the other fit domain when the domain qualifier is dropped. The earlier fixed teacher probe contains zero IDs from the reserved components. Both corpora were used in earlier project work, and the English cache encoded the entire upstream TRAIN release. These numbers establish separation for this particular fit. Document-level independence and overlap with external pretraining remain unverified. [Normalization, licensing and prior exposure](bilingual_sentence_supervision_result.md)

## Reading the partition

Import `scripts.etym.visual_translation_partition`. The `train()` iterator yields fit rows in registered order, including complete source and target tile-key tuples, weight, component and original teacher index. `fit_targets()[row.id]` returns that admitted row’s 1,024-coordinate float32 English vector. `palette()` supplies the 5,736 fit ink tiles; `png(row.zh, bank)` and `png(row.en, bank)` reconstruct native strips from these bytes. [Loader](../scripts/etym/visual_translation_partition.py) · [Fit roster](evidence/visual_translation_partition/fit.ids.jsonl.gz)

`inputs()` yields the original Chinese PNG bytes and source identity in release order. After the assessment owner authenticates the complete emission freeze, `references(freeze_path=path, freeze_sha256=sha)` reads the separate attachment file. Each entry carries all translations, pictured English tile sequences, original IDs, vector indices, credit and source reading in registered order. The first attachment is canonical. [Data preparation](../scripts/etym/prepare_visual_translation_partition.py)
