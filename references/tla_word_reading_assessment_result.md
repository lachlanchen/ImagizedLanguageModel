# Surrounding hieroglyphs help distinguish attested readings of identical word images

On 550 held positions where the same pictured word had multiple training lemma IDs and a different pictured line could supply the same focal word, the contextual reader recovered **433 edition lemma IDs**. The learned focal-only reader recovered 369, the training-frequency reader 370, and the contextual reader given the matched donor line 349. The registered decision passed against all three controls. These positions span 148 source lines and all 24 reserved components. [Pre-fit protocol](tla_word_reading_assessment_protocol.md) · [Scores and intervals](evidence/tla_word_reading_assessment/result.json)

| Control on the same 550 positions | Context only correct | Control only correct | Both correct | Neither correct | Equal-source gain in pp [95% CI] | Equal-component gain in pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Learned focal only | 85 | 21 | 348 | 96 | +11.30 [6.70, 15.86] | +11.77 [7.83, 15.57] |
| Training form majority | 87 | 24 | 346 | 93 | +10.54 [5.87, 15.11] | +11.33 [6.91, 15.30] |
| Matched donor context | 110 | 26 | 323 | 91 | +15.72 [10.03, 21.34] | +16.95 [13.49, 20.43] |

For each source or component, the paired statistic averages the correctness differences at its eligible positions. Each source or component then receives equal weight in its respective mean and bootstrap. Intervals use 10,000 draws with replacement. The additional registered focal-only comparison on **all 653** ambiguous-form positions, including those without donors, gave 509 correct for context and 434 for focal alone, an equal-source gain of 11.34 pp [7.06, 15.79].

## Coverage and complete lines

The 163 held lines contain 1,135 nonempty word positions, each with all four attested fields. The reader gave predictions on 911. At the 224 positions whose exact pictured form was absent from the new FIT inventory, all ordinary arms abstained. These count as errors. Of the 1,135 attached lemma IDs counted by occurrence, 1,058 occurred somewhere in FIT and 877 occurred on the same pictured form. For the 258 positions with exactly one training lemma ID on their form, each ordinary arm was correct 241 times.

| Field | Context, of 1,135 | Learned focal, of 1,135 | Form majority, of 1,135 | Exchanged, of 636 | Complete lines, context / focal / majority, of 163 |
|---|---:|---:|---:|---:|---:|
| Lemma ID | 750 | 675 | 677 | 432 | 25 / 16 / 13 |
| Transliteration | 777 | 689 | 692 | 532 | 22 / 12 / 12 |
| UPOS | 868 | 837 | 840 | 581 | 35 / 28 / 30 |
| Grammatical gloss | 766 | 667 | 673 | 471 | 20 / 6 / 5 |
| All four fields, joint MAP at one word | 604 | 420 | 418 | 316 | — |

The individual fields use marginal winners; the last row uses one complete attested analysis selected by joint probability. Context recovered lemma, UPOS and grammatical gloss throughout **16/163** complete lines, against 5 for focal alone and 4 for form majority. Only three lines had donors for every word; exchanged context recovered the entire lemma sequence on two. Of the 636 exchanged word positions, 435 used a donor from a different held component. Every donor had identical focal ink and a different complete pictured line. [Full occurrence ledger](evidence/tla_word_reading_assessment/scores.jsonl.gz) · [Source and donor reservation](evidence/tla_word_reading_assessment/reservation.json)

## The same ink with two attested lemma IDs

Forty held word forms had at least two distinct attested lemma IDs. The registered greedy pairing produced 127 disjoint pairs of occurrences for 39 forms, spanning 126 lines and all 24 components. Every pair uses different pictured lines. Pair-swap reuses each partner's original contextual prediction. Its donors can differ from the cyclic donors in the main comparison.

| Method | Both correct | Exactly one | Neither |
|---|---:|---:|---:|
| Context | 44 | 64 | 19 |
| Learned focal only | 0 | 93 | 34 |
| Form majority | 0 | 92 | 35 |
| Partner's contextual prediction | 2 | 37 | 88 |

Both attested IDs had already occurred on that form in FIT for 117 pairs. This subset includes all 44 jointly correct contextual pairs. The post-freeze pairing used the two attached IDs, so the 127 pairs describe this specific contrast rather than the prevalence of ambiguity across the corpus. [Pair ledger](evidence/tla_word_reading_assessment/contrast.jsonl.gz)

The first both-correct pair in source order links the sixteenth word slot (zero-based 15) in Earlier Egyptian row 427 to slot 2 in row 12228. The identical focal image takes raw lemma ID 10100 in the first line and 136190 in the second; the context reader selected both. For the first incomplete pair, the reader selected 10050 at slot 5 in Earlier Egyptian row 427 and at slot 1 in Late Egyptian row 3489. The second position bears edition ID 10030. The specimen archive preserves both original whole-line PNGs and identical focal crops for each pair. A separate archive records the first contextual gain and loss against each control. [Paired image archive](evidence/tla_word_reading_assessment/contrast_specimens.zip) · [Predicted analyses and dictionary provenance](evidence/tla_word_reading_assessment/contrast_specimens.json) · [First control transitions](evidence/tla_word_reading_assessment/specimens.json) · [Transition pixels](evidence/tla_word_reading_assessment/specimens.zip)

## Dictionary lookup and generalization

The FIT-restricted dictionary supplies one or more German wordings for the attached lemma at 719 positions. Context returned wording at 580 positions, with the correct attached lemma and its entry at 450. The corresponding correct-ID-with-wording counts are 405 for focal alone and 403 for form majority. Restricting lookup to entries marked `german` gives 296 eligible target positions. Context returned 239 entries with that status and recovered the attached ID on 189. The broader counts include entries marked `ambiguous` for multiple wordings or disagreement between editions. The experiment grades edition IDs and grammatical fields; a dictionary lookup does not establish that a particular German sense is correct in this sentence. [Lookup counts](evidence/tla_word_reading_assessment/contrast_specimens.json) · [Dictionary provenance and qualification](tla_lexical_supervision_result.md)

The new reader trained on 12,549 lines and 64,522 words in 63 components. The held set contains 163 rows and 162 distinct full source images. Verified cross-fold intersections for component, complete pictured source and complete German reference are zero. Every line came from the earlier translation experiment's training partition, and the earlier alignment qualification had programmatically inspected its word annotations. The earlier translation trainer had no word-reader label objective. This evaluation used a prospective split of that previously exposed material, with separate new FIT and reference access. The original translation DEV and TEST cohorts supplied no word-reader data. The editions have no stable ancient-document identifiers, and their hieroglyphs are typeset. The results measure recovery of scholarly annotations on these lines. [Isolated data preparation](evidence/tla_word_reading_data/preparation.json) · [Training protocol](tla_contextual_reading_protocol.md)

Before either prediction or lookup was graded, a single source-only release bound every original line, focal crop, control, candidate and donor. An independent recount of the original occurrence ledger verified all 1,135 target addresses, the ordinary-arm whole-line counts and the paired shared-subset intervals. The raw material comes from the Thesaurus Linguae Aegyptiae under CC BY-SA 4.0; its edition and lexical resource credits are preserved in the data release. [Output freeze](evidence/tla_word_reading/freeze.json) · [Independent recount](evidence/tla_word_reading_assessment/recount.json) · [Corpus credits](tla_translation_data_result.md)

Three fresh CLI runs on the first multiword held line with a spelling associated with multiple training lemma IDs reproduced all 186 candidate records for each method, including their probabilities and dictionary addresses. This line was selected using the source images and training inventory. [CLI replay](evidence/tla_word_reading_cli_multilemma/replay.json)
