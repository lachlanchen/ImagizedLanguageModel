# A second pictured source can supply most of the missing pronunciation spellings

Of 9,710 retained training notes from Duan Yucai’s commentary, 3,605 contain exactly one distinct two-character *fanqie* spelling under the registered parser. None of their input clauses contains an explicit spelling in that form. A separate *Shuowen* pronunciation field for the same headword gives a single spelling that agrees with Duan in **3,007 of 3,605 notes** (83.4%, across 2,999 headwords). Exchanging the field with that of the next distinct training headword gives a match in nine notes. [Prespecified comparison](duan_pronunciation_sources_protocol.md) · [Counts and source hashes](evidence/duan_pronunciation_sources/result.json)

| Available source, matched by headword | No spelling | More than one candidate | Duan’s spelling among candidates | Only candidate agrees | Match after exchanging headword |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Shuowen* pronunciation field | 3 | 4 | 3,011 | 3,007 | 9 |
| Unihan fanqie | 225 | 1,150 | 2,113 | 1,406 | 12 |
| Union of both fields | 0 | 1,883 | 3,131 | 1,522 | 16 |

Among the other training notes, 5,794 contain no spelling recognized by the parser and 311 contain multiple distinct spellings. Of the 3,605 included notes, 1,786 consist entirely of a spelling and a numbered rhyme division. The two external fields yield different nonempty candidate sets on 1,881 notes. The *Shuowen* field passes the registered availability threshold. Using both fields provides more possible spellings but leaves the writer more choices. [Training case ledger](evidence/duan_pronunciation_sources/training_cases.jsonl.gz) · [Source attributions](../datasets/ilm_etym/README.md)

This establishes a training opportunity. Give a writer the external spelling as an image, exchange it on matched inputs and measure whether the generated commentary follows the evidence while preserving other supported content. The spelling field supplies no rhyme division. Literal agreement with Duan is specific to these transcriptions; a difference can reflect a genuine difference between readings or written forms. No development or test note contributed to the census. [Original writer’s factual error on 言](../models/duan_glyph_writer/examples/yan.md)
