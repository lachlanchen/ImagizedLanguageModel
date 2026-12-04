# Egyptian lemma spellings in the 2025 TLA deposit

The academies’ CSV places a persistent TLA lemma ID, a Wikidata lexeme ID, an Egyptological transliteration and a hieroglyphic spelling in separate fields. Of 14,800 distinct lemma IDs, **8,856 have an ordered spelling that renders exactly in the project’s 32-pixel Egyptian sign cells**. For example, data row 2 gives TLA ID `42370`, Wikidata ID `L1381733` and the two signs 𓅱𓏪. The rendering follows the dictionary’s sign order. An individual inscription can use a different spelling or arrangement. [Publisher’s CSV](https://edoc.bbaw.de/files/5402/TLA-lemmata-Wikidata-2024.csv) · [Publisher’s field definitions](https://edoc.bbaw.de/files/5402/TLA-lemmata-Wikidata-2024-README.md)

| Published spelling | Records | Native form |
|---|---:|---|
| Complete single-word sign sequence | 8,856 | 43,648 sign cells spanning 590 distinct tiles |
| Empty field | 5,909 | Unavailable |
| Contains a tagged JSesh code | 31 | Original tag and surrounding signs retained |
| Contains the layout or damage control U+13455 | 1 | Original code retained |
| Contains other non-sign characters | 3 | Two entries contain U+200C and one contains uncertainty marks |

The 8,856 admitted rows have 8,260 distinct native spellings. **493 spellings each belong to multiple IDs**, covering 1,089 entries with as many as five IDs per spelling. All original TLA IDs and all Wikidata IDs are unique within the file. Each admitted ID therefore has one dictionary spelling in this edition. A lookup by image must retain the competing IDs. Only 25 admitted rows have a publisher-supplied German sense field, compared with 740 in the full file. The ledger preserves the language tag and full sense string, including editorial wording. [Counts and source hashes](evidence/tla_lemma_spellings_2025/preparation.json)

## Reading the ledger

`scripts.etym.tla_lemma_spellings_2025.records()` yields all records in CSV order. `spellings()` yields every strict entry, and `palette()` returns the sign tile bytes indexed by SHA-256. The loader authenticates the receipt and requested file using only the Python standard library. This example renders the first admitted entry with the project codec.

```python
from scripts.etym import tla_lemma_spellings_2025 as lexicon
from scripts.etym.tla_translation_data import pack

entry = next(lexicon.spellings())
png = pack([entry["keys"]], lexicon.palette())
```

`row` is the one-based data-record number after the CSV header. Each record retains all fourteen source fields under `raw`, the original signs, their code points, any JSesh tags, the literal IDs and the German field when supplied. Only a strict entry has `keys` and `form_sha256`. The latter hashes the compact JSON list of ordered tile keys using the same convention as a focal word in the reader. A replay recovered the original 1,769,011 CSV bytes from the ledger and checked every accepted sign sequence through PNG rendering and readback. [Loader and builder](../scripts/etym/tla_lemma_spellings_2025.py) · [Original-byte and PNG checks](../tests/test_tla_lemma_spellings_2025.py)

## Provenance and other sources

*Thesaurus Linguae Aegyptiae Lemmata in Wikidata 2024* was published on 19 December 2025 from corpus version 19. Tonio Sebastian Richter and Daniel A. Werning edited it for the Berlin-Brandenburg Academy of Sciences and Humanities, and Hans-Werner Fischer-Elfert and Peter Dils for the Saxon Academy of Sciences and Humanities in Leipzig. The deposited CSV and its derived ledger carry CC BY-SA 4.0. The academy bot submitted the underlying lexemes to Wikidata in December 2024. The signed receipt binds the original CSV, README, font, rendering code and derived data files. [Archival record](https://edoc.bbaw.de/frontdoor/index/index/docId/5402) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

A revision-pinned Wikidata entity independently exposes the same fields for CSV row 1. Lexeme `L1380040`, revision `2286342764`, records TLA ID `10030` in property `P12188` and 𓀀 as its hieroglyphic lemma. The 4,603-byte JSON has SHA-256 `e5fc7a38326ffd80a6b00dc7806679dea519eece103f3a69f609cc7efaf826eb`. Its agreement with the CSV confirms the field mapping for this entry. Both records descend from the same lexical project. Wikidata publishes its structured lexeme data under CC0. [Original entity revision](https://www.wikidata.org/wiki/Special:EntityData/L1380040.json?revision=2286342764) · [Wikidata licensing](https://www.wikidata.org/wiki/Wikidata:Licensing)

The repository’s Earlier and Late Egyptian premium sentence tables supply contextual word attestations with lemma annotations. The sign inventory supplies individual sign codes, and the Demotic table contains transliterations. The LKT book interface addresses book entries and headwords. These documented schemas supply no additional standalone dictionary of Egyptian spellings keyed to TLA IDs. The academy’s separate 2018 vocabulary deposit supplies dated lexical witnesses with its own entry structure. This census used the 2025 dictionary alone and measures source availability. [Repository data schemas](../datasets/ilm_etym/README.md) · [LKT book interface](../scripts/etym/word_graph.py) · [2018 vocabulary deposit](https://edoc.bbaw.de/frontdoor/index/index/docId/2919)
