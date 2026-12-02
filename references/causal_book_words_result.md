# Learning consecutive words from pictured book passages

A visual reader trained on consecutive positions recovered 1,145 of 9,216 published words on 64 additional books. The matched reader trained at passage endpoints recovered 897. Its advantage carried to two words. At three words the difference was unresolved, and a count model using the same interior targets outperformed the neural reader. The prespecified test of autonomous composition failed. [Protocol](causal_book_words_protocol.md) · [Paper](../publication/ilm-nature/manuscript.pdf) · [Model](../models/causal_book_words/)

## What the reader learned from

Three masked attention layers share the computation for all prediction positions in a passage. The input consists of canonical alphabetic runs and intervening separator classes. Case-sensitive cache addresses identify equivalent ink arrays. The learned reader receives a spatial descriptor and position, with a stored book-frequency prior for pointing. A gate combines the probability of selecting a previously pictured spelling and the probability of writing it letter by letter. At inference it compares distinct page words and a width-four spelling search. Output letters are selected from a fixed repertoire of 52 physical shapes. Each emitted word is fed back with a neutral separator for ordinary continuation. This makes the output legible even on a wrong answer. An arbitrary photograph or handwritten Chinese page is outside this reader's measured domain. [Reader and likelihood](../ilm/visual_lm/causal_book_words.py) · [Optical front end and print motor](../ilm/visual_lm/passage_selector.py)

Both 759,351-parameter networks started with identical parameters and ran 7,680 AdamW updates. Each saw the same endpoint at each of 245,723 windows on each of four passes. Both received a further 11,067,862 prediction events. The dense model saw eligible interior positions once each, while the control repeated ordinary endpoints from the same batches. During evaluation we kept 48 new fiction books and 16 new PG-19 volumes separate. Screening 72,157 reserved signatures, each comprising a target and 16 preceding alphabetic runs, removed 37 training windows. The sources were normalized and sampled; these were English print passages with predefined alignment. [Book manifest](evidence/causal_book_words_v1/data.json) · [Training implementation](../scripts/train_causal_book_words.py)

The fits took 137.55 and 144.01 seconds on one RTX 4090 D and peaked at 0.866 and 0.809 GiB of allocated GPU memory. Those figures cover fitting, excluding corpus preparation, held predictions and scoring. A Lean theorem establishes that a composition of prefix-preserving layers remains prefix-preserving. Another shows that four supervision intervals cover all positions. Each real implementation also passed a future-word and punctuation intervention and a gradient comparison on 12 prefixes. The proofs establish properties of the design; semantic accuracy and matched-quality computation require independent measurements. [Lean source](../formal/span_list/CausalBookSupervision.lean) · [Dense fit](../models/causal_book_words/dense/fit.json) · [Endpoint fit](../models/causal_book_words/endpoint/fit.json)

## Independent writing on held books

| Exact published output | Eligible | Consecutive training | Endpoint training | Previous reader | Original endpoint counts | Counts using consecutive targets |
|---|---:|---:|---:|---:|---:|---:|
| First word, all positions | 9,216 | 1,145 | 897 | 918 | 992 | 1,308 |
| First word absent from input | 6,723 | 210 | 132 | 95 | 477 | 668 |
| Ordinary first word | 6,144 | 904 | 746 | 737 | 675 | 958 |
| Entire first two words | 5,618 | 85 | 52 | 46 | 92 | 194 |
| Entire first three words | 5,162 | 8 | 5 | 2 | 6 | 25 |

The first-word gain over the matched control was 2.69 percentage points (paired 95% book-bootstrap interval 2.21–3.18). The two-word gain was 0.59 points (0.36–0.84) and the three-word gain was 0.06 points (−0.06–0.19). The richer count model uses training-only suffix frequencies, backs off from three previous words to zero, and requires support of three. It predicts through the requested horizon without a learned stop. Across the first three steps on 6,144 ordinary prefixes the dense model stopped 58 times; nine stops matched the corresponding reference boundary, out of 1,411 passages with a boundary in that horizon. Accuracy of the entire printed continuation and validity of a different continuation are distinct questions. [All paired scores and stopping counts](evidence/causal_book_words_v1/scores.json) · [Additional count comparison](evidence/causal_book_words_v1/dense_counts.json)

On the reused LAMBADA panel the corresponding first-word counts were 1,008 for dense training, 805 for endpoint training, 590 for the previous fit and 662 for a frequency rule. The new model recovered zero of the 712 endings absent from the page. Against the frequency rule it gained 692 and lost 346 items. This benchmark therefore provides particularly strong evidence about choosing among visible words. [Paired audit](evidence/causal_book_words_v1/lambada.json)

The first held fiction example with three exact words yields **and i felt**. The first long fiction example, chosen by book and passage order before scoring, instead yields **the old man and the man was a wrinkled man and the**. The first PG-19 long example repeatedly writes **the designe**. At the first word 8,070 of 8,071 misses assigned lower model probability to the published target than to the emitted answer. By word three the source word cost an additional 1.74 nats in fiction and 1.53 nats in PG-19 with model-written history. Both the current choice and accumulated errors matter. The independent CPU replay reproduced all 104 sampled streams and stops. Both CLI input routes reproduced the archived ten-cell output for the exact three-word example. [Archived raw predictions](../publication/ilm-nature/evidence/causal_book_streams.zip) · [History intervention](evidence/causal_book_words_v1/histories.json) · [CPU replay](evidence/causal_book_words_v1/replay.json) · [CLI check](evidence/causal_book_words_v1/cli.json)

## Does a change in the premise change the answer?

We also measured complete-alternative preference on COPA. We rendered the premise and a cause or effect connector and scored the two supplied word streams with the frozen model. A contemporary supplementary protocol specified scoring before evaluation; neither model learned from the benchmark. Balanced COPA changes the premise and retains the same options with the correct one reversed. Subtracting a premise-free score from each option leaves the change in log odds between the two premises invariant. Both choices can be correct only when that interaction has the right sign. [Measurement protocol](visual_causal_choice_measurement.md) · [COPA](https://asgordon.github.io/copa.html) · [Balanced COPA](https://aclanthology.org/D19-6004/)

| Premise-adjusted result | Consecutive training | Endpoint training |
|---|---:|---:|
| Original test, correct out of 500 | 224 | 199 |
| Balanced, correct out of 1,000 | 504 | 514 |
| Mirrored pairs with both correct out of 500 | 41 | 51 |
| Pairs favoring the correct change in preference | 255 | 240 |

For the dense fit the paired interval on Balanced COPA was 48.7–52.1%. Without subtracting the premise-free prior it scored 497/1,000. Identical neutral options evaluated in different hardware batches differed by up to 0.000018 nats. The audit shares a single neutral estimate for identical alternatives and uses a 0.0001-nat tie tolerance. One former correct decision became a tie and was counted as incorrect. The original score arrays and both counts are available. The source-independent control has exactly zero interaction on all 500 pairs. [Original scores](evidence/causal_book_words_v1/copa.json) · [Option scores](evidence/causal_book_words_v1/copa_scores.npz) · [Audited result](evidence/causal_book_words_v1/copa_audit.json)

## Consequence for model design

The visual reader often recovers a word already on the page. The suffix counts give a stronger prediction for absent words and short phrases. A next comparison should give the reader this full local predictive distribution and train it to change the odds using the rest of the page. Hold the local law and spelling motor fixed. Compare intact and exchanged distant passages with identical local endings and measure absent words, free continuations, stopping and meaning under premise reversal on independent material. Preserve the count model as a standalone comparator and charge its storage and lookup cost. A semantic or efficiency claim requires held meaning transfer and whole-system measurements at matched quality.
