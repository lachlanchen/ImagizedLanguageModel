# Refining word images retained fragments of meaning on new Mandarin sources

Two masked model reviewers credited the four-pass writer with **0/32 complete translations** and **24/32 replies containing some substantive source content**. Exchanging the input reduced the latter count to zero. The previous genuine free glyph writer produced the only complete translation. Four passes therefore missed the registered requirement for more complete translations than each of the four primary controls. [Preregistered assessment](visual_word_translation_assessment_protocol.md) · [Sealed ballots and paired counts](evidence/visual_word_translation_assessment/meaning.json)

## Whole meanings on the reserved sources

Before fitting, a source-only hash reserved 32 components from the 128 new Mandarin sources. Each reviewer read a separately shuffled packet of 184 distinct source–answer cards. Restoring duplicate images within their original source gave 192 arm instances per ballot. A complete translation had to preserve all essential source meaning and specificity in intelligible grammatical English, with no material omission or unsupported addition, and reach its own EOS. [Source reservation](evidence/visual_word_translation_assessment/reservation.json) · [Corpus and exclusions](word_translation_sources_result.md)

| Response | Stopped whole, primary / second | Some substantive source content, primary / second |
|---|---:|---:|
| Four passes | 0 / 0 | 24 / 24 |
| One pass | 0 / 0 | 26 / 24 |
| Exchanged Chinese input | 0 / 0 | 0 / 0 |
| Earlier ordered glyph writer | 0 / 0 | 4 / 3 |
| Earlier genuine free glyph writer | 1 / 1 | 25 / 25 |
| Permuted word features, four passes | 0 / 0 | 21 / 19 |

Against the earlier genuine free writer, four passes had zero gains, one loss, zero joint successes and 31 joint failures. The difference was −3.125 percentage points (paired 95% source-bootstrap interval −9.375 to 0). Each comparison with one pass, exchanged input and the earlier ordered writer had 32 joint failures and interval [0, 0]. The separately registered permuted-feature comparison also had 32 joint failures. Readers agreed on whole meaning on all 184 distinct cards (κ = 1.00), on partial content on 178 (κ = 0.93) and on the finer fidelity rating on 142 (κ = 0.57). [Independent native and ballot recount](evidence/visual_word_translation_assessment/recount.json)

The first and only paired loss in release order was **真是太好囉！** Both one and four passes printed “That's a so expensive!” The earlier free writer printed “That's good!”, which both readers accepted. All six responses reached EOS. The mention of price introduces a claim the source does not make. There was no paired whole-meaning gain to display. The source is Tatoeba sentence 1646771 by fengli, attributed under CC BY 2.0 France. [Original source and six answer PNGs](evidence/visual_word_translation_assessment/specimens.zip) · [Source credits](evidence/word_translation_sources/source_credits.jsonl)

## Fresh Mandarin translations

The two matched writers trained on the same 59,898 bilingual pairs. Each predicted a word count, filled that many masked word positions plus an end position, and selected a preceding gap for each position. A four-pass answer progressively fixed the most confident word and gap predictions. A one-pass answer fixed them all immediately. The matched permutation reassigned the optical features of English training words while retaining the original word image for emission. The earlier ordered and free glyph writers supplied separate controls. All source and answer PNGs for the external and dictionary cohorts were frozen before the assessment opened the attachments. [Model and training protocol](visual_word_run_translation_protocol.md) · [Joint output freeze](evidence/visual_word_translation/freeze.json)

None of the six arms exactly matched an attached English translation on any of the 128 fresh sources. Four passes and one pass each reached EOS on 127 and exhausted the predicted canvas on one. The permuted writer reached EOS on all 128. The earlier ordered and free glyph writers reached EOS on 97 and 114, respectively, and hit the 192-cell cap on the remainder. Every answer was nonempty and every output surface differed from the fit translations. [Native scores](evidence/visual_word_translation_assessment/scores.json) · [External case ledger](evidence/visual_word_translation_assessment/external.jsonl.gz)

Of 147 attested English alternatives, 72 on 65 sources could be written with one stored prototype per whitespace-delimited word, including attached punctuation. All reference lengths and gaps were supported. The other 75 alternatives contained at least one missing word prototype, accounting for 120 of 1,426 word occurrences. On 14 of 128 sources the four-pass writer also predicted the word count of a fully covered alternative. Two consecutive prototypes can meet with zero gap, and EOS can occur before the last predicted position. Counting those additional paths, a separate exact feasibility calculation found 92 sources reachable at the largest canvas and 39 at the genuine writer’s predicted canvas. Fixing the first pass’s most confident choices reduced the latter count to 13. [Exact wording and coverage](evidence/visual_word_translation_assessment/scores.json) · [Surface-path calculation](word_image_surface_paths_result.md)

## Supplied dictionary senses on previously assessed sources

Each of the 204 earlier Kaikki development headwords had two authentic English definitions and two Chinese examples. Each example was scored independently against both supplied options. A definition can describe only one word of the example. The free answers were generated with no English options. All 408 reached EOS for each of four passes, one pass and the permuted writer. None exactly matched its attached gloss. This dictionary comparison measures sense discrimination and exact gloss wording on reused inputs. Whole translation was judged on the new Mandarin sources. [Dictionary construction and prior exposure](kaikki_chinese_senses_result.md) · [Per-head scores and free outputs](evidence/visual_word_translation_assessment/kaikki.jsonl.gz)

| Candidate score after subtracting the head-only score | Both examples correct / 204 | Individual correct / 408 | Mean signed assignment margin (finite heads) |
|---|---:|---:|---:|
| Genuine, strict native wording | 4 | 203 | 0.00819 (20) |
| Permuted, strict native wording | 5 | 202 | 0.04912 (20) |
| Genuine, pooled unknown events | 40 | 217 | 0.23248 (204) |
| Permuted, pooled unknown events | 48 | 212 | 0.23135 (204) |

Both candidate definitions were fully addressed on 20 heads. On 84 only one was addressed, and on 100 both were unavailable. Strict choices kept all 204 heads and selected the first supplied option on a tie, including two unavailable scores. Without head-only subtraction the genuine fit had 5/204 both correct under strict scoring and 35/204 with pooled unknowns. Exchanging the two genuine calibrated decisions gave 5 and 27, respectively. Head-only scoring always chose the same definition for both examples and earned 0/204 both correct. The coarsened score assigns many distinct unfamiliar spellings to the same unknown event. The signed margin is the sum of both attached scores less the sum of both crossed scores. [Full controls](evidence/visual_word_translation_assessment/scores.json) · [Individual margins and eligibility](evidence/visual_word_translation_assessment/kaikki.jsonl.gz)

The external sample came from one public corpus, with known previous project components excluded. Exposure during external pretraining is unknown. The primary reviewer had judged earlier language panels, prepared English optical sources and contributed a proof about this writer's commitment rule. The second had reviewed two earlier gloss and two translation panels. Each assessed only the assigned source and anonymous reply, without English references or the other ballot. These are model judgments on a fixed sample. [Primary disclosure](evidence/visual_word_translation_assessment/review/primary/ballot.json) · [Secondary disclosure](evidence/visual_word_translation_assessment/review/secondary/ballot.json)
