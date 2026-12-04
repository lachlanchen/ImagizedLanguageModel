# Reading pictured Egyptian words in context

This CPU reader takes a 32-pixel-high grayscale strip of word-spaced Egyptian signs and returns a ranked analysis for each word in sentence order. Each analysis gives an edition lemma ID, transliteration, UPOS and grammatical gloss. The marginal lemma winner also addresses a dictionary record with German lexical wording when available. Multiple German senses can share one ID. [Reader protocol](../../references/tla_contextual_reading_protocol.md) · [Qualified word and dictionary data](../../references/tla_word_reading_data_protocol.md)

## Does context distinguish competing readings?

**The reader recovered the edition's lemma ID on 433 of 550 matched ambiguous word occurrences.** Each pictured form had multiple lemma IDs in FIT and occurred in another reserved line, allowing the same focal ink to be scored with exchanged neighbors. The 550 occurrences spanned 148 lines and all 24 reserved components. All three comparisons passed the registered criterion. The counts below weight occurrences equally. The paired gains and 95% bootstrap intervals weight each source line equally. [Independent assessment](../../references/tla_word_reading_assessment_result.md) · [Scores and paired comparisons](../../references/evidence/tla_word_reading_assessment/result.json)

| Control | Correct lemma IDs out of 550 | Gain from context, percentage points (95% interval) |
| --- | ---: | ---: |
| Learned focal-word reader | 369 | +11.30 (+6.70 to +15.86) |
| Most frequent FIT lemma for that form | 370 | +10.54 (+5.87 to +15.11) |
| Same focal word with exchanged neighbors | 349 | +15.72 (+10.03 to +21.34) |

On 127 pairs with identical focal ink and different edition lemma IDs, context recovered **both readings on 44 pairs**. Both isolated-word controls scored zero pairs, and swapping the two contexts scored two. All 44 successes used readings already seen for that spelling during fitting. Across the full internal cohort the reader recovered 750 of 1,135 lemma IDs, including every lemma in 25 of 163 lines. It abstained at all 224 occurrences of unseen spellings. These scores measure recovery of the edition's annotations on components reserved from the historical training bank. [Independent recount](../../references/evidence/tla_word_reading_assessment/recount.json) · [Original gain and loss examples](../../references/evidence/tla_word_reading_assessment/specimens.zip)

## Run the reader

```sh
python -m scripts.read_tla_words --model models/tla_contextual_reader \
    --source egyptian.png --mode context --output readings.json
```

Use a native strip with 32 × 32 sign cells in the edition's reading order and a white cell at each word separator. Repeated and edge spaces count toward the reported offsets. The CLI needs Python and Pillow for inference. The direct API is `from ilm.tla_contextual_reader import Reader`, followed by `Reader.load("models/tla_contextual_reader").predict(png_bytes, mode="context")`. The release includes the complete frequency tables, learned context statistics and FIT-addressed dictionary. [CLI](../../scripts/read_tla_words.py) · [Lightweight implementation](../../ilm/tla_contextual_reader.py) · [Model state](reader.json.gz)

For a side-by-side view of each word image, its leading lemma probabilities and the addressed German wording, run `python -m scripts.explain_tla_reading --source egyptian.png --output readings.html`. The worked examples show the first same-spelling pair read correctly in both contexts and the first case where the focal-word reader was right and context changed the answer to an incorrect lemma. [HTML reader](../../scripts/explain_tla_reading.py) · [Original images and readings](examples/context/README.md)

Each result preserves the source word index, half-open native cell interval and form hash. Every candidate carries its FIT count, focal prior, predicted probability and the first FIT occurrence supporting that analysis on this form. The four marginal rankings collect probability by field. The most probable full tuple is available independently as `joint_map`. An unseen pictured spelling returns `unknown_form`, empty rankings and null predictions. A known spelling can also have an unattested reading, which the closed candidate inventory cannot select. Missing or uncertain dictionary content retains the edition's status and address. The reader has three modes.

| Mode | Evidence for the analysis |
| --- | --- |
| `majority` | Counts of analyses attested on this exact pictured word |
| `focal` | Those counts plus learned associations with the word's sign unigrams and ordered bigrams |
| `context` | Focal evidence plus the complete pictured word and boundary signs at each of four neighboring positions |

The single training pass read 64,522 word occurrences on 12,549 lines from 63 components. It recorded 13,144 pictured forms, 6,265 lemma IDs and 12,896 joint analyses. The saved tables contain 18,264 distinct form–analysis pairs. All 51,124 feature counts reconcile by both analysis and lemma with the serialized state. The 24 reserved components belong to the independent evaluation. The earlier qualification had already processed this material within the historical translation training set. [Fit receipt](fit.json) · [Split and assessment](../../references/tla_word_reading_assessment_protocol.md)

The serialized state occupies 4,581,384 bytes. The fit took 19.12 seconds through restored-process verification on one pinned CPU. Peak memory measured inside the cgroup was 352,862,208 bytes, with zero swap. Cold model loading took 0.303 seconds in the existing process. On the first 32 FIT lines, containing 184 words and 1,858 candidate evaluations per mode, warm prediction took 32.2 ms with context, 19.4 ms in focal mode and 13.8 ms for majority. An independent replay on a 16-word reserved line with 11 ambiguous positions reproduced all 186 candidate records per mode, including probabilities and dictionary addresses. These timings cover the reported FIT images and machine. [Native CLI replay](../../references/evidence/tla_word_reading_cli_multilemma/replay.json) [Measured times, checksums and source bindings](fit.json)

The model uses Earlier and Late Egyptian TLA sentence editions and bulk lexical records from the Berlin-Brandenburg and Saxon academies. Predictions reproduce editorial annotation conventions. The original German dictionary fields, competing senses and provenance retain their CC BY-SA 4.0 attribution. [Corpus editions and attribution](../../references/tla_translation_data_result.md) · [Lexical editions and screening](../../references/tla_lexical_supervision_protocol.md)
