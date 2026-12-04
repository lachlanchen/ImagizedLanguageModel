# How much do neighbouring hieroglyphs change the probability of a reading?

For the same 540 ambiguous Egyptian word occurrences, the contextual reader assigned the scholarly lemma an average loss of **0.915 bits per word**. With only the pictured spelling and its training frequencies, the loss was **1.337 bits**. All 540 had an attested reading in the training list for that spelling and a second line containing identical focal ink. The surrounding words could therefore change the probability of a reading while the word image itself stayed fixed. [Registered measurement](tla_word_reading_release_protocol.md) · [Probabilities and paired intervals](evidence/tla_word_reading_information/result.json)

| Source supplied to the reader | Mean bits per supported word | Extra bits relative to context, equal weight per component (95% interval) |
|---|---:|---:|
| Original pictured line | 0.915 | — |
| Focal word, learned sign features | 1.389 | 0.470 (0.293–0.621) |
| Focal word, training frequencies | 1.337 | 0.415 (0.232–0.563) |
| Identical focal word in another pictured line | 2.709 | 1.867 (1.471–2.296) |

Each target was the edition's lemma ID. We summed the probabilities of all joint grammatical analyses with that ID and took the negative base-two logarithm. An independent sum over the archived joint analyses recovered all 3,254 finite losses to within 5 × 10⁻¹⁶ bits and agreed on every unavailable value across 4,540 word–condition combinations. The intervals resample the 24 held components. [Per-word ledger](evidence/tla_word_reading_information/words.jsonl.gz) · [Frozen distributions](evidence/tla_word_reading/freeze.json)

The accuracy comparison kept all 550 eligible words, including the ten whose attached lemma was unavailable for the spelling. Context selected 433 correctly, focal features 369, frequency 370 and exchanged context 349. Across all 1,135 occurrences, 224 had a new spelling and another 34 had a known spelling with an unavailable attached lemma. The model assigned those targets zero mass, so its unrestricted mean log loss is infinite. On the 877 supported targets its contextual mean was 0.660 bits. These are word-reading results on a component-held split of typeset, word-divided editions previously used to qualify the corpus. Whole-sentence translation has a separate meaning assessment. [Independent accuracy assessment](tla_word_reading_assessment_result.md) · [Full-sentence translation](tla_translation_assessment_result.md)
