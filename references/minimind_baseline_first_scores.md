# MiniMind as the baseline: first scores (a measurement, not a registered test)

The owner named MiniMind as the baseline on 1 December 2026. This note records where our model stands against it on the day the comparison was first made. Evidence: `references/evidence/minimind_baseline/first_scores.json`; scorer for any causal language model: `scripts/score_causal_lm.py`.

**On MiniMind's own kind of text our count model is far behind: 4.51 bits per character against 2.34 for MiniMind's 26-million-parameter model. It is far cheaper, and it is clearly worse.**

| Model | Trained on | Computation to train | Bits per character on a held-back slice of MiniMind's text | on our Chinese Wikipedia test text |
|---|---|---|---|---|
| MiniMind2-Small, released (26M parameters) | all 1.2 GB of its pretraining text, then chat tuning | about 1.2 hours of pretraining on one RTX 3090 (its README) | **2.335** | 5.976 |
| Our count model (counts, page image, copy memory) | the first 8.1 million characters of the same file (about 2% of it) | 9 CPU-seconds for the counts, 35 for the weights; 7 minutes of wall time in all on a busy four-core machine | **4.508** | 8.481 |
| Our count model trained on Chinese Wikipedia (`models/reader_zh`) | 8.4 million characters of Wikipedia | as above | not scored | 5.405 |

What the table does and does not say:

* The held-back slice was part of MiniMind's training text; it was not part of ours. MiniMind saw about fifty times more text. Both favour MiniMind, and neither explains a gap of 2.2 bits.
* MiniMind's text is instructions and answers of a regular kind. A network learns that regularity; a count of four characters and a copy memory catch little of it.
* On Wikipedia both are out of their text. Our model trained on MiniMind's sample does not know 20,002 of the 262,144 characters (traditional forms); MiniMind's tokenizer spells them in bytes.
* By our own learning curve ([E22](learning_curve_law_result.md), [E36](suffix_memory_2p27_result.md)) more text lowers the count model's loss slowly. Fifty times more text would not bring 4.5 to 2.3.

So the efficiency that has been shown is efficiency at the count model's level of quality. The baseline's quality is not reached. Reaching it at a fraction of the baseline's computation is the open problem, and it needs what counting lacks: a learner for which a context it has not met is like the contexts it has.

MiniMind's 64-million-parameter model is being scored; its numbers are added to the evidence file when they arrive.
