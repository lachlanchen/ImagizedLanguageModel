# ILM-Etym: writing and its history, as data for an imagized language model

Version 0.2.1 · 4 December 2026. The pictured dictionary-part release contains 58,456 English headwords and 3,284 Chinese characters. Its companion shelf records cover all eleven supplied book paths, including two duplicate editions or files. [Training files, licences and book-by-book coverage](pictured_parts/README.md)

ILM-Etym joins what is known about where written forms come from with the forms themselves:

* **Chinese:** 28,274 characters with components, formation type, semantic and phonetic parts, readings from Old Chinese to Mandarin, the complete Shuowen Jiezi (100 CE) with Xu Shen's own analysis parsed, and historical forms from oracle bone to clerical script. The seven image tables contain **333,323 specimens across six stages**. Their nonempty character labels index 14,513 distinct forms, of which 13,823 fall within the Chinese character inventory used in the source statistics.
* **Oracle-bone text:** 10,077 inscribed pieces as sign sequences in reading order, each sign linked to its image.
* **English:** 384,249 word records with morpheme splits, ancestry chains through 1,320 languages, Proto-Indo-European roots and cognates.
* **Egyptian:** 16,379 sentences in Unicode hieroglyphs across Old, Middle and Late Egyptian, with transliteration, lemmas and dates; 13,383 Demotic sentences.
* **Sumerian:** the cuneiform sign inventory of 91,606 tablets, counted by period.

It follows the three-layer contract of [`references/word_origin_ilm_dataset_plan.md`](../../references/word_origin_ilm_dataset_plan.md): a releasable corpus from openly licensed sources (this folder), a private reference library that is not released (below), and historical images kept as evidence with their provenance.

## How things are stored, and why

| Kind of thing | Stored as | Reason |
|---|---|---|
| Text, analyses, readings | UTF-8 JSON Lines or TSV, gzip | Text is the compact form of text. One record per line, stable keys. |
| A modern glyph | its code point, plus `glyphs/stats.json` naming the fonts and their hashes | A printed character is fully determined by (code point, font). Pixels are rendered when needed and never stored. |
| A historical glyph | a 64×64 one-bit bitmap (512 bytes; about 135 bytes after compression) in Parquet | An inscribed form has no code point of its own. Ink on bone, bronze or bamboo is binary; grey levels in a scan are noise. |
| Stroke order of regular script | vector outlines and medians, as text | Strokes are curves in an order, which pixels would lose. |
| Change over time | `zh/stages.tsv` (ordered stages with dates), a `stage` and `stage_rank` on every glyph, `zh/lineage.tsv` (which stages each character has) | Time is an explicit, ordered axis, so a model or an analysis can ask for "the same sign, one stage earlier". |

Each source keeps its own file and its own licence. The joined record of a character is built in memory by the loader; no file mixes licences.

## Files

### `zh/` Chinese characters

| File | Records | Content | Licence |
|---|---:|---|---|
| `unihan.jsonl.gz` | 28,255 | radical, strokes, definition, Mandarin, Cantonese, Tang, fanqie, Sino-Japanese, Korean and Vietnamese readings, variants, phonetic-class and Karlgren indices | Unicode License v3 |
| `ids.tsv.gz` | 27,826 | ideographic description sequences (component trees) | GPL-2.0 (cjkvi-ids, from CHISE) |
| `makemeahanzi.jsonl.gz` | 9,574 | decomposition, formation type, semantic and phonetic component, hint | LGPL-3.0-or-later |
| `wiktionary_glyph_origin.jsonl.gz` | 16,876 | formation type (六書), components with roles and glosses, simplification source, glyph-origin prose, Middle and Old Chinese readings | CC BY-SA 4.0 |
| `shuowen.jsonl.gz` | 9,833 | Xu Shen's entry: text, radical (540 system), fanqie, ancient and Zhou variants, and his analysis parsed into semantic and phonetic parts | Apache-2.0 (data); text public domain |
| `shuowen_duan_notes.jsonl.gz` | 9,355 | Duan Yucai's commentary (1815) by entry | Apache-2.0 (data); text public domain |
| `phonetic_series.jsonl.gz` | 2,490 | each phonetic component with the characters that carry it and their readings | derived |
| `components.tsv` | 4,233 | each component: uses as semantic part, as phonetic part, in decompositions | derived |
| `frequency.tsv` | 9,851 | counts and ranks in 8.4 million characters of Chinese Wikipedia | derived |
| `stages.tsv` | 8 | the stages in order, with dates and medium | this project |
| `lineage.tsv` | 28,101 | character × stage × store: number of images | derived |
| `oracle_corpus.jsonl.gz` | 10,077 | oracle-bone pieces: groups of signs in reading order, each with its label, modern character where deciphered, and glyph id | CC BY 4.0 (OBIMD) |

Formation types, where at least one source gives one (15,652 characters): 13,217 phono-semantic compounds, 1,466 ideogrammic compounds, 327 pictograms, 7 ideograms; 634 where the sources disagree. Where Xu Shen and a modern source both name a phonetic component, they name the same one for 88 % of characters.

### Pictured Chinese headwords with English definitions

The [Chinese dictionary supplement](zh/usage_lexicon_extra.jsonl.gz) provides 130,590 additional English definitions for 101,000 Chinese headwords in the model’s training families. Together with the [earlier training inventory](../../references/evidence/kaikki_chinese_senses/train.senses.jsonl.gz), it covers 158,173 distinct headword–definition pairs on 110,520 pictured headwords. Each additional row records the Chinese headword, English gloss, family used for splitting and a source location. Line numbers in the pinned Kaikki edition begin at one and sense indices begin at zero. Definitions are adapted from English Wiktionary contributors via Kaikki/Wiktextract under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Source edition and attribution](../../references/evidence/visual_usage_lexicon/preparation.json) · [Image lookup and coverage](../../references/visual_usage_lexicon_result.md)

### `glyphs/` historical forms

| File | Images | Characters | Licence |
|---|---:|---:|---|
| `evobc_oracle.parquet` | 75,681 | 1,762 | CC BY-NC-SA 4.0 (EVOBC) |
| `evobc_bronze.parquet` | 47,314 | 3,452 | CC BY-NC-SA 4.0 |
| `evobc_spring_autumn.parquet` | 9,118 | 1,905 | CC BY-NC-SA 4.0 |
| `evobc_warring_states.parquet` | 80,042 | 7,222 | CC BY-NC-SA 4.0 |
| `evobc_seal.parquet` | 13,432 | 9,147 | CC BY-NC-SA 4.0 |
| `evobc_clerical.parquet` | 3,568 | 2,890 | CC BY-NC-SA 4.0 |
| `obimd_oracle.parquet` | 104,168 | 1,723 deciphered, plus undeciphered signs | CC BY 4.0 (OBIMD) |
| `regular_strokes.jsonl.gz` | 9,574 characters | stroke outlines and medians in order | Arphic Public License |

Columns of every glyph file: `glyph_id`, `char` (the modern character it writes; empty for an undeciphered sign), `stage`, `stage_rank`, `source`, `bits`. The OBIMD file adds where the sign stood: `piece`, `group`, `group_kind`, `order`, `label`, `sublabel` and the crop box `x`, `y`, `w`, `h` in the published hand copy.

Decode one glyph: `np.unpackbits(np.frombuffer(bits, np.uint8)).reshape(64, 64)`; ink is 1. Each glyph was cropped to its ink, scaled to fit 60×60 and centred. Polarity is decided from the image border and flipped when the crop is mostly ink, the rule registered for experiment E17.

522 character labels have specimens in all six historical stages, 558 in exactly five and 755 in exactly four.

### `en/` English

| File | Records | Content |
|---|---:|---|
| `words.jsonl.gz` | 384,249 | `morphemes` (form, kind, gloss) with the kind of formation; `ancestry` (relation, language, term, gloss) in order; `roots`; `cognates`; `doublets` |
| `etymology_text_00.jsonl.gz` | 384,181 | the etymology prose of each record |
| `affixes.jsonl.gz` | 4,305 | prefixes, suffixes, infixes and combining forms with glosses and their own ancestry |
| `morphemes.tsv` | 25,722 | inventory: 2,531 prefixes, 1,375 suffixes, 83 interfixes, and bases used in three or more words |
| `pie_roots.tsv` | 1,473 | Proto-Indo-European roots with their English descendants |
| `languages.tsv` | 1,320 | language codes in the ancestry chains |

274,628 records carry a morpheme split (225,673 affixations, 36,334 compounds, 8,298 blends); 121,978 carry an ancestry chain. All from Wiktionary through Wiktextract (kaikki.org), CC BY-SA 4.0.

### `egy/` Egyptian and `sux/` Sumerian

| File | Records | Content | Licence |
|---|---:|---|---|
| `egy/sentences.jsonl.gz` | 16,379 | hieroglyphs (Unicode), transliteration, lemma ids, parts of speech, glossing, German translation, date range, stage | CC BY-SA 4.0 (Thesaurus Linguae Aegyptiae) |
| `egy/demotic.jsonl.gz` | 13,383 | the same without hieroglyphs (Demotic script is not in Unicode) | CC BY-SA 4.0 |
| `egy/signs.tsv` | 751 | sign, Gardiner code and class, counts by language stage | derived |
| `egy/stages.tsv` | 5 | Old Egyptian to Coptic with dates | this project |
| `sux/signs_by_period.tsv` | 620 | cuneiform sign, name, counts in each of ten periods | derived from SumTablets, CC BY 4.0 |
| `sux/periods.tsv` | 11 | period, dates, tablets, sign counts, entropy | derived |

## Loading

```python
from ilm import etym

c = etym.characters()["明"]          # the joined record of one character
c["ids"], c["formation"] if "formation" in c else None
c["shuowen"][0]["text"]              # Xu Shen's entry
c["stages"]                          # {'oracle': {'evobc': 65, 'obimd': 3}, 'bronze': {...}, ...}

for stage, images in etym.lineage("馬").items():
    print(stage, images.shape)       # oracle (198, 64, 64) ... clerical (1, 64, 64)

g = etym.glyphs(stage="seal")        # every seal-script image, as arrays
```

## The private tier (not in this repository)

In the first extraction, three books were parsed into the same shapes. They are under copyright, so their text is kept out of the repository and goes only to the owner's Drive folder. `private_tier_stats.json` holds counts only.

| Book | Parsed into | Records |
|---|---|---:|
| Jin Jeong-gi, *English Root Dictionary* (Chinese edition, 2009) | root units with origin language and meaning; word entries with morpheme analysis, Chinese definition, example | 407 units; 3,609 entries, 2,307 with a validated analysis |
| Jin Jeong-gi, *English Affix Dictionary* (Chinese edition, 2009) | prefix and suffix units; word entries as above with English definitions | 31 units; 3,299 entries, 1,959 validated |
| John Ayto, *Word Origins*, 2nd edition (2005) | headword, century of first record, history, cited source forms with language and gloss, related words | 6,994 entries; 19,079 cited forms in 122 languages |

An analysis counts as validated when its morphemes are found in the word in order, the table row was unambiguous, and any prefix sits at the start of the word. The two Jin books are optical transcriptions with noise; the unvalidated entries are kept and flagged.

## What is not here, and why

* **Richard Sears' collection (hanziyuan.net, "Uncle Hanzi").** The site's own source repository states that its content is protected from hot-linking and crawlers, so it was not fetched. Wikimedia Commons hosts a large released subset (the Ancient Chinese Characters project) but rate-limited this build's shared address. `scripts/etym/build_glyphs.py` stores any glyph set in the same format, so a local copy of that collection can be added without changing anything else.
* **Two scanned books** in the owner's folder (*Hanzi ziyuan* and *Hanzi yanbian wubai li*) were inaccessible through the earlier Drive connector. The local shelf now includes their image regions and confidence-filtered transcriptions.
* **Egyptian and cuneiform images.** The text is here; sign shapes come from Unicode fonts. Photographs of tablets and reliefs are a later addition.

## Known limits

* A character's `stage` is the label its source gave it. Stages overlap in time and differ in medium; `zh/stages.tsv` gives conventional date ranges, not dates of individual images.
* Formation analyses disagree between sources for 634 characters. All are kept under `by_source`; the consensus is a majority and is absent when there is none.
* Readings use the first listed reading of each source. Characters with several readings are not disambiguated.
* The oracle-bone crops come from hand copies, not rubbings. 11,151 annotated signs whose crop held no ink are in the corpus without an image.
* EVOBC is licensed for non-commercial use with share-alike. Anything built from `glyphs/evobc_*` inherits that.

## Sources and attribution

`sources.json` records every fetched file with its URL, size, SHA-256, licence and retrieval date; `MANIFEST.json` records every file of this folder the same way.

* Unihan Database, Unicode Consortium.
* cjkvi-ids (CJKV Ideograph Database), from the CHISE project.
* Make Me a Hanzi, Shaunak Kishore; stroke data from Arphic Technology's fonts.
* Wiktionary contributors, extracted by Wiktextract (Tatu Ylonen), kaikki.org.
* Shuowen Jiezi data, shuowen.org; 說文解字注 from the CJKVI dictionary database.
* EVOBC: Guan et al., *An open dataset for the evolution of oracle bone characters*, 2024.
* OBIMD: Oracle Bone Inscriptions Multi-modal Dataset, Key Laboratory of Oracle Bone Inscription Information Processing.
* Thesaurus Linguae Aegyptiae, Berlin-Brandenburg and Saxon Academies of Sciences.
* SumTablets: Simmons, Diehl Martinez and Jurafsky, 2024.

## Rebuild

```
python3 scripts/etym/fetch_sources.py      # pinned downloads with receipts
python3 scripts/etym/build_zh.py           # Chinese tables
python3 scripts/etym/build_glyphs.py       # glyph store (needs the EVOBC archive)
python3 scripts/etym/build_en.py           # English tables
python3 scripts/etym/build_scripts.py      # Egyptian and Sumerian tables
python3 scripts/etym/parse_books.py        # private tier, from the owner's books
python3 scripts/etym/validate.py           # manifest, lineage index, checks
```
