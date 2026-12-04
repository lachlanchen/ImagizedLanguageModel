# Egyptian word readings with pictured dictionary evidence

Give the reader a typeset Egyptian line. For each word it returns a proposed TLA lemma ID, the fitted reader’s original analysis, and any closer dictionary spellings with their edition and row addresses. The optional interlinear page places the pictured word beside those entries. An exact match can still produce an incorrect reading. In the first development loss, both dictionaries attached *mwt.t* (69330) to the closest spelling, while the sentence edition assigned 69300. [Inspect the original page](examples/dev_loss.html#word-2) · [All four paired examples](examples/README.md)

## Read a line

The command runs from the repository root with Python, NumPy, Pillow and RapidFuzz installed.

```sh
python -m scripts.read_indexed_tla_dictionary \
  --source models/tla_dictionary_reader/examples/test_gain.png \
  --output reading.json --html reading.html
```

The input is a 32-pixel-high grayscale PNG with one native sign per 32-pixel cell and white separators between words. In the example, the fourth word is three sign edits from an entry for *sꜣḥ* (126990) and four edits from the closest training spelling. Both the reader and the edition select 126990. The German wording “Nachbarn; Freunde” comes from the 2018 dictionary. The output JSON preserves the full training prediction separately so that a changed lemma cannot inherit another lemma’s grammatical analysis. [Original source, competing readings and entry](examples/test_gain.html#word-3)

## What the dictionary contributes

The underlying reader learned from 64,522 annotated word occurrences. A familiar spelling keeps its fitted contextual reading. For an unfamiliar spelling, the reader compares the whole sequence of pictured signs to training spellings and to two published dictionaries. A dictionary suggestion qualifies when its distance is strictly smaller and every equally close dictionary spelling carries the same lemma ID. All other words retain the fitted nearest-spelling suggestion. The combined index contains 21,137 editorial records, 11,577 distinct pictured spellings and 12,454 lemma IDs. Of those IDs, 8,395 were absent from the fitted reader. [2018 dictionary](../../references/tla_dictionary_spelling_result.md) · [2025 dictionary](../../references/tla_lemma_spellings_2025.md) · [Cross-edition audit](../../references/evidence/tla_dictionary_reader_audit/edition_overlap.json)

| Correct lemma on unfamiliar spellings | Development (330) | Test (331) |
|---|---:|---:|
| Fitted nearest spelling | 111 | 114 |
| Also admit exact dictionary matches | 121 | 126 |
| Also admit closer nonidentical dictionary spellings | **139** | **136** |
| Same optical rule with reassigned dictionary IDs | 102 | 106 |

This retrospective comparison used 522 previously studied lines. The dictionary corrected 57 baseline errors and introduced seven. It recovered the edition ID on 43 of 208 occurrences where the ID was absent from annotated training, including 26 through nonidentical dictionary spellings. All 2,578 familiar occurrences retained their complete original records. On 139 of the 208, the correct ID was absent from the set of closest dictionary entries even with unrestricted tie resolution. The separate carrier-disjoint evaluation enrolled nine eligible groups per split against a minimum of twelve, so independent replication remains open. These measurements concern word identification from segmented typeset signs. [Assessment and specimens](../../references/tla_dictionary_reading_result.md) · [Optical limits](../../references/tla_dictionary_ceiling_result.md) · [Carrier census](../../references/tla_carrier_word_result.md)

## CPU cost and verification

The dense reference command is `python -m scripts.read_tla_dictionary`, with the same arguments. In the original paired run over 522 complete lines, adding dense dictionary lookup increased summed request time from 2.764 to 3.328 seconds. The indexed implementation subsequently reproduced all 3,239 complete word records, including every tied form. Across three paired warm traversals on one CPU core, the median times were 3.277 seconds for dense and 2.862 seconds for indexed reading, a 12.7% reduction. In that replay, constructing the index took 0.241 seconds within a 1.611-second cold restore. The comparison used the same CPU reader in both paths. [Original timings](../../references/evidence/tla_dictionary_reading/timing.json) · [Complete indexed replay](../../references/evidence/tla_dictionary_lookup_runtime/result.json) · [Lean certificate and search algorithm](../../references/tla_dictionary_lookup_certificate.md)

The index state, its source receipt and its native tile bank total 1,974,663 bytes. The entire indexed CLI, including both preceding readers and all required project files, occupies 12,376,138 bytes plus Python and the three installed packages. Both commands reproduced a gained reading and a lost reading in isolated Python processes using only the listed project files and their installed dependencies. [Deployment manifest](deployment.json) · [Index contents and bindings](fit.json)

The dictionary and corpus material derives from the Thesaurus Linguae Aegyptiae and its contributing Berlin-Brandenburg and Saxon academies. The source reports identify the editions, contributors, record numbering and rendering conventions. Source-derived records and pictures retain their CC BY-SA 4.0 attribution. Editorial dictionary records and sentence annotations share a scholarly tradition. [Corpus attribution](../../references/tla_open_form_data_result.md) · [2018 spellings and rights](../../references/tla_dictionary_spelling_result.md) · [2025 spellings and rights](../../references/tla_lemma_spellings_2025.md)
