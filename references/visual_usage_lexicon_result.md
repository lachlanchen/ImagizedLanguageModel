# Dictionary coverage of pictured Chinese usages

A training-only supplement adds 130,590 Chinese headword–English definition pairs from English Wiktionary. The combined dictionary contains 158,173 distinct pictured pairs across 110,520 headwords. The supplement adds 101,000 headwords whose families belong to the existing training partition. A second pass recovered all 130,590 definitions at their recorded source addresses. [Data and attribution](../datasets/ilm_etym/README.md) · [Preparation receipt](evidence/visual_usage_lexicon/preparation.json)

Among the 408 pictured usages from 204 development headwords, the expanded dictionary contains a phrase extending across the requested headword in 102 usages. The former inventory covered 16. No development headword occurs by itself as a headword in either training inventory. The comparison reads only the Chinese input pixels. It measures which phrases can supply evidence for a sense decision. [Selection protocol](visual_usage_lexicon_protocol.md) · [Coverage counts](evidence/visual_usage_lexicon/coverage/result.json)

| Exact optical match in the usage | Former dictionary | Expanded dictionary |
| --- | ---: | ---: |
| At least one headword anywhere | 336 | 372 |
| Whole usage as a dictionary headword | 14 | 75 |
| Multi-glyph phrase overlapping the requested headword and extending beyond it | 16 | 102 |
| Phrase containing the entire requested headword and extending beyond it | 16 | 97 |

The first newly covered compound in source order is 老兵. Its dictionary entry gives “veteran; old soldier” at source row 85,699, sense zero. The other usage for 老 on the same page, 王老, yields no matching entry. Even a correct definition of the compound leaves a separate question about what 老 contributes inside it. The neural comparison tests whether training on these additional pairs improves free definitions from a pictured usage. [All input-image spans and record addresses](evidence/visual_usage_lexicon/coverage/spans.jsonl.gz) · [PNG lookup](../scripts/etym/visual_usage_lexicon.py) · [Training protocol](visual_dictionary_writer_protocol.md)
