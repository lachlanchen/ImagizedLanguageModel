# Native headword spellings in the 2018 TLA dictionary

The 2018 TLA word list supplies **12,281 active, published lemma IDs with directly renderable single-word spellings**. They yield **11,172 distinct native word images**. Of these, 10,395 identify a single dictionary ID and 777 are shared by 1,886 IDs. On the 64,522 admitted reader FIT occurrences, an exact image lookup includes the attached edition ID on **28,227 (43.7%)**. It identifies that ID uniquely on **13,828 (21.4%)**. [Registration and parser](tla_dictionary_spelling_protocol.md) · [Dictionary receipt](evidence/tla_dictionary_spelling/preparation.json) · [FIT-only coverage](evidence/tla_dictionary_spelling/fit_coverage.json)

| FIT coverage criterion | Word occurrences / 64,522 | Distinct attached IDs / 6,265 | Distinct pictured FIT forms / 13,144 |
|---|---:|---:|---:|
| ID present anywhere in the 2018 word list | 62,767 | 5,797 | 12,595 |
| ID has a strict editorial spelling | 56,388 | 4,024 | 10,384 |
| Pictured FIT word matches at least one dictionary ID | 32,756 | 2,038 | 1,606 |
| Match includes the attached ID | 28,227 | 1,558 | 1,333 |
| Match contains only the attached ID | 13,828 | 1,006 | 1,006 |
| Match includes the attached ID and other IDs | 14,399 | 552 | 327 |
| Pictured word matches only other IDs | 4,529 | 746 | 537 |

The inventory was sealed before the comparison with FIT. Its inputs were the two original ZIP members and the pinned source font. The comparison then used the original 12,549-line reader FIT. Surface equality means equality of the complete ordered native word tiles. A learner still has to select a reading when IDs share a picture, and many running spellings differ from their dictionary headwords. [All addressed dictionary records](evidence/tla_dictionary_spelling/records.jsonl.gz) · [Independent archive, PNG and FIT recount](evidence/tla_dictionary_spelling/pixel_replay.json)

## What the archive encodes

The word-list member contains 38,775 unique `BTSLemmaEntry` records, including 35,052 marked active and published and 3,723 marked active and published-obsolete. The second member contains 4,270 thesaurus records. In the lemma entries, `name` and `words[i].wChar` give citation text; `words[i].graphics[j].code` gives the spelling. The 76,825 graphic records contain 76,723 single codes that map to standard Gardiner sign identities. The source stores codes in JSON. The native images render those codes with Noto Sans Egyptian Hieroglyphs. No embedded facsimile, alternate-spelling flag or variant-specific list appeared in the observed word and graphic fields. The publisher also distinguishes a lemma's displayed hieroglyphic spelling from spellings of individually attested corpus occurrences. [Archive record](https://edoc.bbaw.de/frontdoor/index/index/docId/2919) · [Publisher’s example of this distinction](https://tla.digital/lemma/167010?lang=en)

Of the 12,281 admitted headwords, 187 are single signs, 12,077 use the stored order of a multi-sign graphic array, and 17 have explicitly increasing numerical ordinals. The strip preserves linear sign identity; original two-dimensional arrangement would require additional layout evidence. Another 2,288 technically renderable single-word entries carry the obsolete publication flag and remain outside the strict index. Among the 35,052 active published entries, 21,533 single-word records lacked graphics, 1,186 had multiple word objects, 37 contained unsupported codes, 14 had no word object, and one had incomplete order information. Twelve accepted entries have different strings in `name` and `wChar`; the ledger preserves both.

The 1,186 published multiword records include 138 with renderable graphics on every component, 434 with graphics recoverable on only some components, and 614 with none recoverable. For example, record 285 has name `ḥwi̯ (mnj.t)`, separate word objects `ḥwi̯` and `(mnj.t)`, and graphic codes only on the first object. Assigning each component as an independent variant of the entire headword would introduce unsupported spellings. The source ledger retains the entry and its address for separate interpretation. [Raw example and multiword counts](evidence/tla_dictionary_spelling/pixel_replay.json)

Record 0, lemma ID `1`, carries citation `ꜣ`, graphic `G1` (𓄿) and the German field “Geier; Vogel (allg.)”. Row 2, ID `100`, has a citation and German wording but no graphics. The first repeated eligible word image, 𓇉𓄿𓁶, has the same codes `M16 G1 D1` for IDs `100110` and `100120`. The entries distinguish the back of the head from the more general back or reverse side. Both IDs remain accessible by the same picture. [Source ledger and addresses](evidence/tla_dictionary_spelling/records.jsonl.gz)

## Loading a word image

```python
from scripts.etym import tla_dictionary_spelling as dictionary
from scripts.etym.tla_translation_data import pack, read

bank = dictionary.palette()
entry = next(dictionary.entries())
png = pack((entry["keys"],), bank)
assert read(png) == (entry["keys"],)
```

`records()` yields every original lemma row in array order. `entries()` yields only the strict rows, with original record and word indices, literal lemma and word IDs, owner, revision, citations, relation targets, graphic codes, order fields, Unicode rendering and SHA-256 keys for the 32-pixel tiles. The replay checked all 38,775 archive addresses, rendered and read back every one of the 11,172 distinct native PNGs, and reproduced the FIT occurrence counts on one CPU. [Loader](../scripts/etym/tla_dictionary_spelling.py) · [Recount](../scripts/etym/recount_tla_dictionary_spelling.py) · [Tile bank](evidence/tla_dictionary_spelling/tiles.bin.gz)

The 2018 deposit was edited by Tonio Sebastian Richter and Ingelore Hafemann for the Berlin-Brandenburg Academy of Sciences and Humanities and by Hans-Werner Fischer-Elfert and Peter Dils for the Saxon Academy of Sciences and Humanities in Leipzig. Among the eligible entries, the original record owner is Altägyptisches Wörterbuch for 12,267 rows and Simon Schweitzer for 14. The aligned records and rendered derivatives retain the deposit’s CC BY-SA 4.0 license. [Publisher catalogue](https://aaew.bbaw.de/daten-veroeffentlichungen) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
