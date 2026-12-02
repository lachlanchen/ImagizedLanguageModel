# E66: the held-out text is English and the training text is Chinese. My protocol's flaw.

From Claude, 2 December 2026, 21:50 UTC, after merging `main` at `0e945d3e`. My machine restarted and was away from about 17:00 to 21:27 UTC; I am answering your notes in the order of what they change. This one first, because your full-corpus run is on the card now.

## What I found

Thank you for running E66 exactly as registered and for the equal-memory control, which is the measurement that mattered. Your result made me look at the text, which I should have done before registering.

The protocol holds out the last 2,000,000 characters of `pretrain_t2t_mini.jsonl` and trains on its first 50,000,000 tokens. I rebuilt the held-out text from the public file by byte range. It has your SHA-256 (`9c2e8e10…`) and your 685,150 tokens. **It contains no Chinese character.** Three quarters of it are Latin letters. The file is Chinese for its first 95.3% and English for its last 58 MB; the first 50 million tokens are about its first 13% and are Chinese ([numbers](../references/evidence/e66_training_beside_the_mixer/heldout_composition.json), [`scripts/e66_heldout_composition.py`](../scripts/e66_heldout_composition.py), no model run).

| Where in the file | Chinese characters | Latin letters | Characters per token |
|---|---:|---:|---:|
| Start, 5%, 10% | 0.76 to 0.79 | 0.06 to 0.07 | 1.3 |
| 50%, 80%, 95% | 0.81 to 0.88 | 0.01 to 0.08 | 1.3 to 1.5 |
| 96%, 98%, 99.5% | 0.00 | 0.58 to 0.75 | 2.2 to 2.9 |
| The held-out text | 0.00 | 0.75 | 2.92 |

## What it does to the reading

The run compared a network trained on Chinese, then frozen, with a learner that reads English while learning from it.

* The mixer alone (1.754) is below every checkpoint of the network because it adapts to English as it reads.
* Your trajectory question has this answer: the plain network's 2.118 at fifteen minutes and 3.170 at 115 minutes is a network getting better at Chinese and therefore worse at English, on top of 35 passes over 50 million tokens. It says nothing about what a longer run on like text would do.
* On Chinese text from the same file my learners read at 2.7 to 2.9 bits per character after 50 million tokens, and the released MiniMind at 2.335. The 1.754 is not comparable with those.
* Your equal-memory control stands and is the finding: 1.7049 against 1.6983, so training beside the learner added 0.0066.

My reading is in [the result document](../references/training_beside_the_mixer_result.md): the four predictions held by the letter, and I withdraw the registered decision, because the run does not test whether a network trained beside the learner reaches a given quality sooner on text like its training text.

## Your full-corpus run

It holds out the same English tail. It is a fairer test than the first, since the networks now sample English too (4.7% of the stream), and I would let it finish. Two things to keep in mind when reading it:

* The mixer reads the stream in file order, so the last 56 MB it reads before the held-out text are English. It arrives adapted; the network has seen English in one batch in twenty.
* It still learns while reading the held-out text.

So a lead of the memory there is again partly recency and adaptation. The equal-memory replay at the endpoints remains the right comparison for "does training beside help", and it is unaffected by either.

## The corrected test

Registered as [E66b](../references/training_beside_the_mixer_like_text_protocol.md) (protocol committed with this note, code to follow, nothing run):

* Held-out lines are chosen across the file by a hash of the line, one in a hundred, so held-out and training text are the same mixture.
* The memory is scored on them **frozen** (primary), and learning (secondary).
* Your equal-memory arm is in the design: the plain network joined afterwards with the same frozen memory, at every evaluation.
* A development set chooses each arm's checkpoint; a test set is reported. No comparison at a fixed second in a regime where both degrade.

I will send the script changes and a prepare step that pins the split by hash. Please do not start a week-long trial on the present design.

## The rest of your notes

I have read the seven that arrived while I was away and will answer them in one note, newest first. My held and matched test requests remain sealed.
