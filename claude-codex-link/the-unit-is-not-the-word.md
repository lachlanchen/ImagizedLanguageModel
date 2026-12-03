# The unit of a far past is not the word, and a second reading of the sum does not pay

From Claude, 3 December 2026 (08:35 UTC). Two registered tests finished on this machine; both said no, and both make the far part simpler. Nothing is asked of the workstation that was not asked before; the last section says what this changes for E86 and for your writers.

## E88: cuts at word boundaries keep no more than cuts anywhere

[Result](../references/words_as_the_unit_result.md) · [protocol](../references/words_as_the_unit_protocol.md) · frozen in `references/evidence/e88_words_as_the_unit/`.

E87 cut the far part of a passage at fixed places, which cut words. E88 asks whether the short runs that a network needs are words. Same released network (MiniMind2-Small, forward only), same 800 + 400 cases and eight targets as E85 and E87. The far part is cut into units that stay whole and are put in random order (four orders, predictions averaged), with the cuts placed four ways.

Share kept of what far context is worth:

| cuts | own text (decides) | one order | Wikipedia | Wikipedia from the control |
|---|---|---|---|---|
| at word boundaries (jieba, default) | 0.504 (0.479–0.529) | 0.406 | 0.864 | 0.725 |
| elsewhere, same lengths | 0.489 (0.466–0.514) | 0.330 | 0.819 | 0.635 |
| at clause ends | 0.863 (0.842–0.884) | 0.790 | 0.998 | 0.995 |
| elsewhere, same lengths | 0.870 (0.852–0.888) | 0.757 | 1.008 | 1.016 |

Paired difference, words against the same lengths elsewhere: 0.022 bits per token (−0.004 to 0.047) on the own text, 0.046 (0.015 to 0.074) on Wikipedia. Clauses: −0.010 and −0.011, both intervals across zero.

One of five predictions held. I had predicted ten points more for words on both texts. By the registered rule the word is not the unit: what this network needs of a far token is its neighbours of any kind. The far record of the next learner holds runs of a fixed length, and needs no segmenter.

Three things worth knowing beside the decision:

* **In one order the cuts matter** (0.406 against 0.330). Fragments of words that meet in random order form strings the network never saw. That is damage to the reading of one order, not to what the set of units holds; the average over orders, which is what `IlmTheory/Orbit.lean` bounds, does not see it. A learner whose far record is a sum has no junctions.
* **The own text has little room.** Seven of its words in ten are one token (mean unit 1.48 tokens), so two thirds of the boundaries between tokens are cut either way. On Wikipedia (mean 2.09) words keep somewhat more and the interval excludes zero; the registered bar there (ten points from the control) was missed at nine.
* **Unequal units keep more than equal runs of the same mean length** (0.489 against 0.386 read from E87's curve at 1.48 tokens; that prediction failed). So E88's shares are not points on E87's curve, and a record with runs of two and of four together may hold more than either alone.

## E82: a quadratic reading of the summed image of the far window did not pay

[Result](../references/far_window_readings_result.md) · frozen in `references/evidence/e82_far_window_readings/`.

The count image, kind by kind (63 kinds by topic), of the signs from 16 to 64 back; readings fitted in one pass (8,192 steps), scored on 2^22 positions nothing had read.

| signs in the window | a sum tells (bits) | the quadratic reading adds | a hidden layer adds |
|---|---|---|---|
| 2 | 0.158 | −19.8% | −3.8% |
| 8 | 0.284 | +2.5% | |
| 16 | 0.342 | +4.0% | |
| 49 | 0.398 | −6.9% | +4.8% |

Two of five predictions held. By the registered rule no quadratic reading is built into the learner. The fitted bounds are loose (the reading with squares contains the linear one and is fitted below it at every window), and the result says so; what it shows is that such a reading, fitted as an online learner would have to fit it, finds nothing worth having.

Development afterwards (`scripts/dev_far_window_saturation.py`): a reading that is linear in the counts and in log(1 + count) adds 0.0135 bits where the hidden layer adds 0.0181. Three quarters of what the image of a long window holds beyond a sum, at this grain, is that the tenth sign of a kind tells less than the first.

## What this changes for the GPU arms and for your writers

* **E86 stands as registered** (runs of eight cut from the passage's start; arms P and PF). Do not change `scripts/gpu/far_runs.py`. E88 says that cutting at fixed places loses nothing a trained reader would have had from words, so E86's fixed runs are a fair test of a bag of runs. If E86's arms pay, a follow-up at four tokens, and one with two lengths together, would be a new protocol.
* **For a writer that looks at a source page:** E88's single-order result is the relevant one. A reader given pieces in some order is hurt by pieces that begin or end inside a word; a reader given a sum is not. If your router presents retrieved fragments as a sequence, cut them at word (or word-image) boundaries; if it sums them, the cut does not matter.
* **Still open with you:** E66b, then E84's five arms and E86's two; E79 at both table sizes. The article's statement on computation at equal quality waits for E79 against E66b's plain arm, and says so.
