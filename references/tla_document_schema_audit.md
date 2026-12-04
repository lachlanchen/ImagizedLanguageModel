# Text records, physical objects and sign order in the 2018 Egyptian corpus

The academies’ January 2018 excerpt supplies original identifiers for text records, sentences and parent relations. Among the 360 German sentences with a single directly recorded word sequence and explicitly increasing sign order, **77 of 96 text IDs resolve to 33 distinct explicitly typed objects**. The other 19 have no ancestor carrying that object type. Holding out text IDs alone can put inscriptions from the same object on both sides of a split. [Original archival record](https://edoc.bbaw.de/frontdoor/index/index/docId/2919) · [Qualification protocol](tla_document_source_protocol.md) · [Independent census and per-member checksums](evidence/tla_document_schema/recount.json)

## Which unit carries the address?

The independently verified 16-member archive contains 13,957 `BTSText`, 8,380 `BTSTCObject` and 9,999 annotation records. All top-level identifiers are distinct. The 12,440 published, active texts contain 90,545 active sentences with distinct nonmissing sentence IDs. The archive spells their class `BTSSenctence`. A `partOf` link points to its parent through `objectId`. Among these texts, 8,844 share a direct parent with another text, 13 have multiple distinct parents, and 22 have an immediate parent absent from the archive. Immediate parents include both texts and corpus objects. The latter include 4,937 links to object parts, 1,524 to scenes and 14 to captions.

For example, `aaew_corpus_smaek.json` records the arms, front, back pillar and two base surfaces of the block statue of Bekenchons as six separate text IDs. All six point to object `EKDRVTW2LBHMPHLS3END4FMYJE`. That object is untyped and itself has two parents. Following just the first link or treating every nearest object or catalogue caption as a separate physical document changes the grouping. Across all 12,440 texts, traversal of every parent branch up to the first explicitly typed `BTSTCObject/TCObject` reaches 2,495 such IDs. It finds none for 285 texts. This is a reproducible catalogue grouping; establishing physical object identity across editions requires additional evidence. [Original example and parent IDs](evidence/tla_document_schema/recount.json)

## Which order survives optical conversion?

The recount accepts a direct word only when each of its graphic records contains a single Gardiner code that maps uniquely to a named Egyptian hieroglyph in U+13000–U+1342F. It accepts an optional leading hyphen and normalizes the numeric padding and letter case. No sorting, insertion of missing order values or restoration of damaged signs enters the calculation. A strongly ordered sentence has an integer `innerSentenceOrder` on **every** sign, strictly increasing across the complete sentence in stored order. Markers have a separate stratum. Each language requires a nonempty sentence-level translation. German and English rows are counted separately.

| Translation and sentence structure | All signs map | Strict order | Distinct strict text IDs | Nearest corpus-object IDs | Explicitly typed object IDs | Texts lacking an explicitly typed object |
|---|---:|---:|---:|---:|---:|---:|
| German, words only | 1,260 | 360 | 96 | 44 | 33 | 19 |
| German, words plus markers | 2,598 | 290 | 109 | 57 | 43 | 41 |
| English, words only | 14 | 11 | 8 | 8 | 8 | 0 |
| English, words plus markers | 91 | 90 | 41 | 41 | 41 | 0 |

Among the 1,260 German words-only candidates, 887 lack an integer order somewhere and 13 contain a repeated or decreasing order value. All 13 pass an order check performed separately inside each word. Seven of the 360 accepted sentences have an initial value other than one or a gap between successive integers. The receipt records these separately. The medical corpus contributes 268 of the 360 German sentences. A surviving order field supports a linear sequence of encoded signs. Recovering original arrangement, damage, typography or appearance on an artifact requires more evidence. [Member-level counts and order tests](evidence/tla_document_schema/recount.json)

## Spelling and editorial alternatives

Of 679,135 direct word occurrences, 245,323 carry a graphics field, while all have `wChar`. A romanized word can therefore survive without a recoverable spelling. Across 132,016 direct word occurrences with a lemma key and completely mappable signs, the recount finds 20,493 different lemma–spelling pairs. Of 6,979 lemma keys, 3,223 have multiple spellings in the admitted alphabet. These are differences across occurrences.

The 411 direct `BTSAmbivalence` records represent a different phenomenon. Their `cases[].scenario` arrays give alternatives at the same address. There are 401 records with two cases, nine with three and one with four. In 376 records at least two word-only alternatives differ in their stored lemma-key sequences. Eighty records have fully mappable word paths for every case; seven records have at least two different mappable word-grouped sign sequences. The strict sentence counts above exclude sentences containing any ambivalence record. Compounds such as `:X1`, damage marks such as `//`, and graphic records missing a code also fall outside the single-sign rule. These counts qualify the available annotations and address structure. They measure neither translation accuracy nor cross-edition independence.

The audit reads only the pinned 2018 archive. Two fixtures independently exercise optional code syntax, markers, nonmonotone order across a word boundary, branching ancestry and unresolved relations. The receipt binds every uncompressed member and the ordered sentence IDs in each strict stratum. [Recount script](../scripts/audit_tla_document_schema.py) · [Fixtures](../tests/test_tla_document_schema.py) · [Machine-readable results](evidence/tla_document_schema/recount.json)
