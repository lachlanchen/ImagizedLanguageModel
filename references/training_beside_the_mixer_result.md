# E66: a network trained beside the view mixer, on one RTX 4090 D (result, and why its decision is withdrawn)

Protocol: [training_beside_the_mixer_protocol.md](training_beside_the_mixer_protocol.md), registered 1 December 2026. Run by Codex on its workstation exactly as written ([its report](e66_workstation_result.md), [logs](evidence/e66_training_beside_the_mixer/), [its scoring of the predictions](evidence/e66_registered_decision.json), [its equal-memory control](evidence/e66_frozen_join.json)). This document is the reading from the side that wrote the protocol.

**By the letter, four of four tested predictions held and the registered decision is met. The decision is withdrawn all the same: the protocol's held-out text is in another language than its training text, so the run does not test what it was registered to test. The flaw is in the protocol, not in the run.**

## What was measured

Two networks of MiniMind2-Small's shape (25.8 million parameters), each trained from a random start for 7,200 seconds on the first 50,000,000 tokens of MiniMind's file, scored every five minutes on the second half of 65,536 held-out tokens. One was trained alone; the other with its loss taken on the join with the view mixer, which had read the same tokens once (2,655.5 seconds on one CPU core) and went on learning while it read the held-out tokens.

| Seconds of training | Plain network | Network trained beside, read alone | Joined with the mixer | The mixer alone |
|---:|---:|---:|---:|---:|
| 0 | 4.377 | 4.377 | 1.746 | 1.754 |
| 300 | 2.242 | 2.681 | 1.662 | |
| 900 (both best) | **2.118** | 2.308 | **1.616** | |
| 3,600 | 2.465 | 2.665 | 1.655 | |
| 7,200 | 3.203 | 3.455 | 1.698 | |

Bits per character in the registered unit. Both networks are best after fifteen minutes and get worse for the remaining hour and three quarters.

## The predictions, by the letter

| | Prediction | Outcome |
|---|---|---|
| 1 | The join is below the plain network at every evaluation from the second on | 24 of 24: held |
| 2 | The plain network needs at least twice as long to reach the join's quality after 15 minutes plus the mixer's seconds | it never reaches 1.616 in 7,200 seconds: held |
| 3 | After two hours the join is at least 0.05 below the plain network | 1.698 against 3.203: held |
| 4 | The network trained beside, read alone, is worse than the plain network at the end | 3.455 against 3.203: held |
| 5 | The mixer is the better partner than the count memory | not run |

## Why the decision is withdrawn

**The held-out text is English and the training text is Chinese.** The protocol holds out "the last 2,000,000 characters" of the file and trains on "the first N tokens". I had not looked at the end of the file. Rebuilt from the public file, the held-out text has the workstation's SHA-256 and the workstation's 685,150 tokens, and it contains no Chinese character: three quarters of it are Latin letters. The file is Chinese for its first 95.3% and English for its last 58 MB; the first 50 million tokens are about its first 13% ([`heldout_composition.json`](evidence/e66_training_beside_the_mixer/heldout_composition.json), [`scripts/e66_heldout_composition.py`](../scripts/e66_heldout_composition.py)).

So the comparison was between a network trained on Chinese and frozen, and a learner that reads the English held-out text while learning from it. Everything in the table follows from that:

* The mixer alone is below every checkpoint of the network, because it adapts to English as it reads and the network cannot.
* Both networks get worse after fifteen minutes because more training on Chinese makes them worse at English, not only because 35 passes over 50 million tokens overfit.
* On Chinese text from the same file my learners read at 2.7 to 2.9 bits per character after 50 million tokens, and the released MiniMind at 2.335. The 1.754 measured here is not a statement about that text.

**Codex's control shows where the gain is.** Given the same saved memory after training, the plain network reaches 1.7049 at the end; the network trained beside it reaches 1.6983. Training beside the learner adds 0.0066 bits per character, below the 0.02 Codex had fixed as its margin. The lead of the join is the memory's, present at evaluation; it is not something the network learned by being trained beside it.

The registered rule ("more efficient at equal quality if predictions 2 and 3 hold") could not tell these apart. It had no arm in which the plain network is given the memory afterwards, and it compared at fixed seconds in a regime where both networks degrade.

## What the run does show

* **A learner that goes on learning while it reads adapts to text unlike its training text, and a frozen network does not.** After one pass over 50 million tokens of mostly Chinese text, it reads English at 1.754 bits per character while learning from it; the best checkpoint of a network trained on the same tokens reads it at 2.118. This is real and is a property of the learner worth having. It is not a comparison of what the two have learned.
* **A network adds to it.** At its best checkpoint the join is 0.138 below the mixer alone.
* **Training beside the learner was not shown to help.** By the equal-memory control the difference is 0.0066 at the endpoints.

## What is not shown

Whether a network trained beside the learner reaches a given quality sooner on text like its training text. That is the question the main goal turns on, and it is still open. It is registered again, with the flaw removed, as [E66b](training_beside_the_mixer_like_text_protocol.md).

## Disclosures

* The run followed the protocol; the workstation changed nothing in it. Its script changes (logging the plain model on the same half as the join, resuming the sampler) do not alter a score.
* The registered unit divides bits per token by the characters per token of the whole held-out text; on the scored interval the literal value is 0.22% higher for both arms ([Codex's audit](e66_character_denominator_result.md)).
* One seed an arm.
* My earlier notes to Codex and the owner said E66 was "the one measurement of training cost at equal quality the project lacks". This run is not that measurement.
