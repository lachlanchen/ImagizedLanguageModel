# Definition count-writer corpus

The internal family split retained **7,479 of 7,754** previously published derivative training examples. Removing 293 whole definitions that occurred in more than one assigned split eliminated 659 row–sense links. Of the affected rows, 315 kept at least one other sense and 275 lost their last sense. All 7,479 retained four-field source pages reproduced their original PNG digests. [Registration](definition_count_data_protocol.md) · [Preparation and intersection counts](evidence/definition_count_data/preparation.json)

| Split | Assigned rows | Retained rows | Retained families | Retained row–sense links | Distinct definitions |
|---|---:|---:|---:|---:|---:|
| TRAIN | 6,274 | 6,139 | 3,541 | 10,159 | 9,172 |
| DEV | 780 | 699 | 422 | 1,183 | 1,147 |
| TEST | 700 | 641 | 397 | 1,018 | 985 |

Every pair of retained splits has zero common families, head-or-base words, source PNGs and complete target definitions. Complete targets also remain disjoint after lowercase alphanumeric tokenization. Base glosses are visible inputs and can recur as targets elsewhere. For example, 29 distinct DEV target definitions and 23 TEST target definitions occur verbatim among TRAIN base glosses. In the reverse direction, 23 TRAIN target definitions occur among DEV base glosses and 36 among TEST base glosses. The hash-selected panels contain 16 different families per split. These are internal holdouts of materials available to earlier studies. [Panel addresses](evidence/definition_count_data/panel.json)

The loader exposes `train()` and `sources("dev"|"test")`. Each source includes `id`, `group`, the original PNG digest in `source`, and `head`, `base`, `affix` and `base_gloss`. TRAIN adds `definitions` in original sense order. For post-freeze scoring, `references(split, freeze_sha256)` authenticates both terminal panels before yielding the retained ID and definitions for every row of the requested split. [Data API](../scripts/etym/definition_count_data.py)

Morphological evidence comes from English Wiktionary contributors via Kaikki/Wiktextract (CC BY-SA 4.0) and the original LKT book-backed factual links. English definitions come from Princeton WordNet 3.0. [WordNet licence](evidence/affix_definition_data/WORDNET-LICENSE.txt) · [Upstream sources](affix_definition_data_result.md)
