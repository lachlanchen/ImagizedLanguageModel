# A glyph language model trained on dictionary prose

The book-trained eye can serve as the front end of a causal language model. Across held headwords, a recurrent predictor reduced next-glyph loss from 5.262 bits under training frequencies to 2.504 bits. With a familiar question it also recovered variable-length answers from English and Chinese dictionary entries. The first reserved rewordings defeated both languages on the two-answer test. [Trained weights, sample images and commands](../models/dictionary_stream/) · [Paper with original pixels](../publication/ilm-nature/manuscript.pdf)

## What was trained

The fixed convolutional stem comes from the earlier two-typeface reader trained with masked imagery from nine books. It supplies a 256-dimensional measurement per aligned glyph. A learned projection and a forward GRU predict the next training shape. The inputs to all learned layers are derived from glyph images. Training uses canonical shape identities as the cross-entropy targets and can cache repeated optical measurements. Decoding feeds back the actual chosen glyph's optical features. The training repertoire has 512 classes and 511 distinct bitmaps because the horizontal and midline ellipses share a rendered shape. The caller sets the generation length. [Architecture](../ilm/visual_lm/dictionary_stream.py) · [Registered protocol](dictionary_stream_protocol.md)

One RTX 4090 D trained the predictor for four passes on 60,000 windows with 3,278,980 possible within-window transitions per pass. The training set contained 27,870 windows from *Word Origins*, 5,802 from Jin's root dictionary, 5,586 from his affix dictionary, 2,080 from the oracle-script EPUB, 15,871 from public English entries and 2,791 from the Shuowen. The split used a normalized headword hash across sources. Identical held windows were excluded from training. We omitted the five scans with unkeyed OCR from this language split. Earlier optical training used their imagery and may have encountered held shapes. The inputs in this experiment were rendered transcriptions. The preceding study measures the distinct task of reading real word crops.

We then froze the causal layers and trained the request reader, backward passage reader and start/end scores for twelve epochs on 10,441 English and 4,685 Chinese entries, with two requests per entry. Each answer is a contiguous span of up to 40 visible glyphs in an entry of at most 160. A separately trained optical character recognizer is unnecessary for this aligned interface. The complete model has 381,682 parameters. Peak tensor allocation for the primary study was 415,104,512 bytes, excluding CUDA runtime allocations. [Training receipts, counts and per-source coverage](evidence/dictionary_stream_v1/fit.json)

## Prediction and writing

| Measure | Held result |
|---|---:|
| Eligible next-glyph positions out of all positions | 321,136 / 328,543 |
| Untrained predictor, bits per eligible glyph | 9.049 |
| Training unigram | 5.262 |
| Smoothed two-glyph count model, post-fit comparison | 3.848 |
| Trained causal predictor | 2.504 |
| Most likely next glyph correct with reference history | 171,260 / 321,136 |
| First freely predicted glyph correct on the public continuation panel | 22 / 41 |
| Complete 16-glyph free continuations correct | 0 / 41 |

Only 2,860/4,061 Shuowen positions were eligible; the pooled figure is dominated by English and scores only supported targets. The free panel contains 32 English and nine Chinese prefixes long enough for 16 input and 16 reference glyphs. There were 151 exact aligned positions among 656 emitted glyphs. Greedy free writing often lost the attested continuation even when the first glyph was correct. The count comparator uses a fixed smoothing mass of 32 training unigrams and exactly the neural scoring mask. No matched-quality comparison with a general LLM was made. [Original reference and emitted PNGs](../publication/ilm-nature/evidence/dictionary_stream_answers.zip) · [Independent counts and replay](evidence/dictionary_stream_v1/replay.json)

## Does the visible entry determine the answer?

| Both answers exactly correct | English, 1,144 entries | Chinese, 516 entries |
|---|---:|---:|
| Entry with familiar wording | 1,102 | 515 |
| Earlier reserved question forms | 0 | 0 |
| Headword alone | 0 | 0 |
| Original headword with exchanged entry body | 19 | 0 |
| Original entry with exchanged questions, graded against original requests | 0 | 0 |
| Explicit punctuation rule on the transcription | 995 | 515 |

The English task asks for an ancestral form and its quoted gloss in a natural entry containing both. For 26 English entries sharing a spelling with a different eligible history, 24 received both answers correctly. Of 2,288 English answer occurrences, 1,647 had strings absent from the supervised English answer collection; the corresponding Chinese count was 377/1,032. Copying a source span makes these new strings possible. The Chinese task asks for the first definition before 也 and the attributed phonetic component. The upstream sound label for 夜 is 省 although the passage says 亦省聲. The reader wrote 亦. The fixed score retains this discrepancy. The punctuation baseline ties the reader on Chinese. [Per-question counts and controls](evidence/dictionary_stream_v1/scores.json)

## Does adding paraphrases teach the request?

Starting from the same checkpoint, each arm trained only its query GRU and boundary readout for eight additional epochs. One repeated the two original phrasings. The other sampled ten additional phrasings per intent while keeping the same number of examples and updates. Four further paired prompt strings per language were reserved before either fit. Each column reuses the same held entries. The comparison measures wording transfer on these prompts. [Registered comparison and wording](dictionary_question_variation_protocol.md)

| Both correct on each fresh pair | English repeated | English varied | Chinese repeated | Chinese varied |
|---|---:|---:|---:|---:|
| Pair 1 | 0 | 0 | 505 | 2 |
| Pair 2 | 0 | 0 | 0 | 0 |
| Pair 3 | 1,111 | 1,112 | 510 | 0 |
| Pair 4 | 30 | 0 | 0 | 0 |
| Total | 1,141 / 4,576 | 1,112 / 4,576 | 1,015 / 2,064 | 2 / 2,064 |

Familiar wording remained accurate under varied training (1,113/1,144 English and 515/516 Chinese). Which question was asked remains the weak point. The registered wording-transfer criterion failed, and the primary checkpoint remains the default. The first follow-up invocation exited before its first optimizer update because the differentiable GRU was in evaluation mode. The training-mode correction preceded both completed fits. Original GPU scores are frozen. On CPU all 3,320 primary answers and 41 free continuations reproduced the archived pixels. Across 19,920 follow-up answers per arm, two repeated-arm and seven varied-arm responses differed across executions. Figure 1 uses the actual CPU outputs. [Matched fits and all scores](evidence/dictionary_stream_v1/variation.json) · [All transfer outputs](../publication/ilm-nature/evidence/dictionary_question_transfer.zip) · [Figure source strips](../publication/ilm-nature/evidence/dictionary_stream_replays.zip)

An exact image recount locates the failure. On 2,058 of 2,064 fresh Chinese question pairs, varied training copied the same one of the two correct spans for both questions. The same occurred on 3,367 of 4,576 English pairs. A writer can therefore identify and copy plausible evidence perfectly while answering the wrong request. For disjoint accepted images on a fixed page, a correct pair has to change its output. The existing Lean theorem proves this necessity, and the archived-image recount measures its violation directly. [Lean proof](../formal/span_list/PicturedQuestionSwitch.lean) · [Recount and paired gains and losses](evidence/dictionary_stream_v1/error_counts.json)

This experiment establishes local predictive learning and question-dependent extraction for familiar formulations. The next learning comparison should test recognition of intent on independently authored prompts before changing the passage reader. Free explanations, autonomous stopping, unsegmented page reading and historical glyph generation remain distinct objectives.
