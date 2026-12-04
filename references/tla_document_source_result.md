# Document-addressed Egyptian sentence images in the 2018 TLA deposit

The January 2018 archive yields **360 Egyptian–German pairs and 11 Egyptian–English pairs** with fully renderable direct spellings and an increasing recorded order for every sign. The 360 German rows contain only **173 distinct Egyptian strips**. Eighty of the German rows repeat a complete Egyptian source or a German translation in the previously used premium edition. The release retains every row and gives the earlier addresses for every match. [Data and checksums](evidence/tla_document_source/preparation.json) · [Conversion rules](tla_document_source_conversion.md)

| Coverage | German | English |
|---|---:|---:|
| Active, published text records containing an active translated sentence | 11,519 | 100 |
| Active sentences with a sentence-level translation | 86,149 | 2,647 |
| Direct words only, every sign maps and renders | 1,260 | 14 |
| Direct words only, every sign also has increasing recorded order | 360 | 11 |
| Distinct text records supplying these strict sentences | 96 | 8 |
| Distinct Egyptian source strips in the release | 173 | 11 |
| Rows with markers and otherwise renderable, increasing signs, excluded | 290 | 90 |

Across the 16 archive members, 12,440 of 13,957 text records were active and published. They contained 90,545 active sentences. Another 1,749 sentences carried neither a German nor an English sentence translation. Among the 1,260 German words-only candidates, 887 lacked an integer order at one or more positions and 13 contained a repeated or decreasing order. Ambivalence records preserve parallel editorial analyses. All 350 sentences containing at least one such record were excluded. Romanized readings remained available for many words whose graphic fields were empty. The source images reproduce the recorded sign sequence with publisher word boundaries. Recovering original quadrat arrangement, physical damage and appearance would require additional graphic evidence. [Independent schema census and examples](tla_document_schema_audit.md)

## Repeated material across editions

The comparison searched both original premium JSONLs in full. All 16,379 Egyptian strings and German strings were compared after NFC normalization and consolidation of whitespace. The native comparison preserves exact space cells. The pinned renderer could encode 13,652 premium Egyptian strings and 16,292 premium German strings. A failure on one side leaves the other side eligible. Every match below is a whole sentence or complete German alternative. Counts are rows among the 360 strict German pairs. [Complete row-address matches](evidence/tla_document_source/rows.jsonl.gz) · [Reverse join and pixel replay](evidence/tla_document_source/pixel_replay.json)

| Match with the premium edition | Normalized text | Native strip |
|---|---:|---:|
| Egyptian source | 74 | 74 |
| German translation | 75 | 72 |
| Either side | 80 | 80 |
| Both on the same premium row | 69 | 66 |

One of the 11 English rows also repeated a premium Egyptian source. The German rows resolve to 33 distinct explicitly typed carrier objects. For 86 of those rows, spanning 19 text records, no carrier of that type could be resolved. The medical member contributed 268 of the 360 German sentences. Excluding exact matches alone cannot establish historical independence. A subsequent document split can use the publisher’s full parent graph and repeated-surface addresses. [Hierarchy index](evidence/tla_document_schema/hierarchy.json) · [Partition protocol](tla_document_partition_protocol.md)

## Loading the native strips

The loader verifies the compressed row ledger and tile bank. Each row gives the member and zero-based text and sentence positions, original text and sentence IDs, text owner, direct parent IDs, resolved carrier IDs, and each word’s original graphic codes and order. Each sentence translation carries its own language, original field index, text and ID. For the first accepted sentence, the words begin with the codes `S29 -D21 -E27 -N35` at orders 1–4. The next word begins at order 6. Its source is text record `4OE237JTBZAP7IHOPRTBWQD7DY`, sentence index 14 in the historical biography member, recorded under Gunnar Sperveslage. The preserved gap illustrates the eligibility rule. [First admitted row and first exclusions](evidence/tla_document_source/examples.json) · [Loader and converter](../scripts/etym/tla_document_source.py)

```python
from scripts.etym import tla_document_source as data

bank = data.palette()
for row in data.rows():
    egyptian_png = data.pack(row.source, bank)
    for translation in row.translations:
        target_png = data.pack(translation["target"], bank)
        assert data.read(target_png) == translation["target"]
```

All 371 source PNGs and 371 translation PNGs round-tripped through the native codec. The verifier reopened their addressed archive records, checked all 282 tile payloads, matched the ordered German and English sentence IDs to the independent schema census, and reversed the cross-edition join against the original premium files. The preparation and replay ran on one CPU core. [Verifier](../scripts/replay_tla_document_source.py) · [Replay receipt](evidence/tla_document_source/pixel_replay.json)

The *Thesaurus Linguae Aegyptiae* 2018 excerpt was edited by Tonio Sebastian Richter and Ingelore Hafemann for the Berlin-Brandenburg Academy of Sciences and Humanities and by Hans-Werner Fischer-Elfert and Peter Dils for the Saxon Academy of Sciences and Humanities in Leipzig. The ledger preserves the publisher’s record-owner credits. The corpus and these derived images and aligned records are distributed under CC BY-SA 4.0. [Academies’ data catalogue](https://aaew.bbaw.de/daten-veroeffentlichungen) · [2018 deposit](https://edoc.bbaw.de/frontdoor/index/index/docId/2919) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
