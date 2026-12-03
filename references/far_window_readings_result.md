# E82: what a second reading of the far image tells (result)

Run on 3 December 2026 as registered in [the protocol](far_window_readings_protocol.md), with the one change the protocol allows recorded at its end before any real position was read (the number of steps doubled after the first check of the estimator recovered 75% of a planted difference where 80% was required; the repeated check recovered 83%). Frozen in [`references/evidence/e82_far_window_readings/`](evidence/e82_far_window_readings/result.json) with the loss of every reading in every block scored (`partial.jsonl`). Script: [`scripts/e82_far_window_readings.py`](../scripts/e82_far_window_readings.py).

**Two of five predictions held, one of them only by the letter. By the registered rule the quadratic reading is not built into the learner, and the article does not say that a quadratic reading holds what the far image holds beyond a sum.**

## What was done

MiniMind's tokens in the order of the file, each replaced by its kind by topic (63 kinds: the first six turns of its path in the learner's tree built from far company). For a window of distances back, the far image of a position is the count, kind by kind, of the signs standing in the window. Six windows, all beginning sixteen signs back: 2, 4, 8, 16, 32 and 49 signs. On each, readings of the image were fitted together to the kind of the next sign, in one pass over 512 blocks of 65,536 positions from the first 2^28 tokens (8,192 steps), and scored on 4,194,304 positions nothing had read (tokens 281,018,368 to 285,212,672; 64 blocks; differences with standard errors over blocks):

* **linear**: a constant and a linear reading of the image;
* **squares**: those and a term for the square of each count;
* **quadratic**: a constant, a linear reading and every product of two counts;
* **network** (2 and 49 signs): one hidden layer of 256 rectified units on the image.

## Result

Bits per sign. With no far sign the kind of the next sign costs 5.684 bits.

| signs | places back | a linear reading tells | squares add | products of unlike kinds add | the quadratic reading adds | as a share | the network adds |
|---|---|---|---|---|---|---|---|
| 2 | 16 and 24 | 0.158 | −0.027 | −0.004 | −0.031 ± 0.000 | −19.8% | −0.006 ± 0.000 (−3.8%) |
| 4 | 16 to 19 | 0.217 | −0.018 | +0.012 | −0.006 ± 0.000 | −2.8% | |
| 8 | 16 to 23 | 0.284 | −0.011 | +0.018 | +0.007 ± 0.000 | +2.5% | |
| 16 | 16 to 31 | 0.342 | −0.006 | +0.020 | +0.014 ± 0.001 | +4.0% | |
| 32 | 16 to 47 | 0.383 | −0.046 | +0.038 | −0.008 ± 0.005 | −2.1% | |
| 49 | 16 to 64 | 0.398 | −0.066 | +0.039 | −0.027 ± 0.008 | −6.9% | +0.019 ± 0.000 (+4.8%) |

Block by block (64 blocks of 65,536 positions):

| signs | the quadratic reading adds: median | blocks where it adds | worst block | the network adds: median | blocks where it adds |
|---|---|---|---|---|---|
| 2 | −0.031 | 0 of 64 | −0.036 | −0.006 | 0 of 64 |
| 4 | −0.006 | 0 of 64 | −0.011 | | |
| 8 | +0.007 | 63 of 64 | −0.001 | | |
| 16 | +0.015 | 62 of 64 | −0.005 | | |
| 32 | +0.010 | 42 of 64 | −0.188 | | |
| 49 | −0.004 | 27 of 64 | −0.278 | +0.019 | 64 of 64 |

Four things can be read from the tables.

1. **A sum of the far window tells a good deal, and most of it early.** The linear reading of 49 far signs tells 0.398 bits of 5.684; more than half of that is told by the first four signs of the window, and the last seventeen signs (48 to 64 back) add 0.016.
2. **The quadratic reading, fitted in one pass, did not pay.** It tells less than the linear reading at 2, 4, 32 and 49 signs and 2.5% and 4.0% more at 8 and 16. At the two longest windows its mean is carried by a tail of blocks where it is far worse (0.19 and 0.28 bits in the worst block), where the median block gains 0.010 at 32 signs and loses 0.004 at 49.
3. **The split is the same at every window.** Products of counts of unlike kinds add from four signs on (0.012 rising to 0.039 bits); squares of counts subtract at every window. The prediction that squares would carry the second reading at 49 signs failed.
4. **A small network on the same image finds something a sum does not.** At 49 signs it tells 0.019 bits more than the linear reading (4.8%), in every one of the 64 blocks. At 2 signs it tells 0.006 less, in every block.

## What the fits bound, and how loosely

Each fitted reading is a lower bound on what a reading of its form can tell. The bounds are not equally tight, and the result itself shows it:

* The squares reading contains the linear one, so its best fit cannot tell less. Fitted, it tells less at every window (by 0.006 to 0.066 bits). That difference is the estimator's, not the text's.
* At two signs E81 found, with tables, that a sum misses 2 to 3% of what the two far signs tell. Here both the quadratic reading (−19.8%) and the network (−3.8%) are below the linear reading at two signs. The estimator does not find a pair term of that size; it loses about 0.006 bits (network) to 0.03 bits (quadratic) to its own noise.
* The check on a synthetic stream recovered 83% of a planted quadratic part of 0.088 bits. Its kinds were about equally common. The real kinds are not: counts are centred and scaled kind by kind before products are taken, a rare kind's scaled count is large when it occurs, and its products are larger still. That is where the tail of bad blocks comes from. The check did not exercise it.

So the registered measurement does not show that the image of the far window holds no pair part. It shows that a second reading of the registered form, fitted the way the learner would have to fit it (one pass, a fixed number of steps, no regularisation), does not find one worth having, and that a bounded reading (a hidden layer) finds 4.8%.

## Predictions

| | prediction (at 49 signs unless said) | outcome |
|---|---|---|
| 1 | a linear reading tells at least 0.2 bits | **held**: 0.398 |
| 2 | the quadratic reading adds between 3% and 30% of that | **failed**: −6.9% |
| 3 | the share at 49 signs is at least twice the share at 2 signs | **held by the letter only**: −6.9% against −19.8%; both are below zero and the comparison says nothing about accumulation |
| 4 | at 2 signs products of unlike kinds add more than squares; at 49 squares add more than products | **failed**: at 49 signs squares subtract 0.066 and products add 0.039 |
| 5 | the network adds no more than twice what the quadratic reading adds | **failed**: the network adds 0.019, the quadratic reading subtracts 0.027 |

## Decision, by the registered rule

* The quadratic reading adds less than 3% at 49 signs. **Pair terms do not accumulate into a part worth a second reading at this grain; the reading is not built**, and the article says so.
* Prediction 5 failed. **The far part is to be designed for what the network finds and the quadratic does not**, and the article does not say that a quadratic reading holds what the far image holds beyond a sum. The theorem stands as a theorem (`IlmTheory.Pairs.pairsOnly_iff_quadratic_reading`: a score with no term of three signs is a constant, a linear and a quadratic reading of the image); what is withdrawn is the inference from it to a design.

The protocol asks what the split between squares and products and the comparison at two signs say about saturation. They do not settle it. Squares subtract at every window, which a good fit of a saturating count would not do (a square term with a negative weight bends a count downward and could only help); the network adds nothing at two signs, where no count exceeds two, and adds at 49, where counts are large. Both are what saturation would give and both are also what the estimator's noise gives. A development measurement with readings that are linear in a saturated image was made after this result (below).

## Development after the result: three quarters of what the network finds is saturation

Not registered; the positions scored are this test's score stretch, which the test had read ([`scripts/dev_far_window_saturation.py`](../scripts/dev_far_window_saturation.py), [`evidence/far_pair_structure/far_window_saturation.json`](evidence/far_pair_structure/far_window_saturation.json)). The same stream, kinds, fitting blocks, steps and estimator; the window of 49 signs; readings that are all *linear* in a fixed transform of the counts.

| reading of the image of 49 far signs | adds to the linear reading of the counts (bits) | as a share |
|---|---|---|
| the network of the test, fitted again | +0.0181 ± 0.0002 | 4.5% |
| linear in the counts and in log(1 + count) | +0.0135 ± 0.0002 | 3.4% |
| linear in the counts and in whether a kind is present | +0.0069 ± 0.0002 | 1.7% |
| linear in log(1 + count) alone | +0.0032 ± 0.0002 | 0.8% |
| linear in presence alone | −0.0971 ± 0.0007 | −24.4% |
| the network given counts and log(1 + count) | +0.0220 ± 0.0003 | 5.5% |

A linear reading that is also given the logarithm of each count finds three quarters of what the hidden layer finds (0.0135 of 0.0181 bits), and is better than the linear reading in every block. The logarithm alone is a slightly better image than the count. Presence alone is far worse: how many signs of a kind stood in the window matters, but the tenth sign of a kind tells much less than the first. This is the reading the fourth prediction had in mind (*many signs of one topic are not as many witnesses*) in a form that a one-pass fit can use: not a square, which is unbounded, but a concave function of the count, read linearly. On top of it the network still adds 0.0085 bits.

For the learner this is a cheap candidate: a count of kinds over the far window passed through a logarithm, read by the linear units that already read the field. Its size at this grain is 0.0135 bits per sign, a thirtieth of what the linear reading tells.

## What it means for the learner

* No quadratic reading of the field. Development had already tried hidden units between the field and the questions, squared (`field_hidden`), and found them worse in one pass; this result agrees from the side of the text.
* What a network finds beyond a sum in 49 far signs is 0.019 bits per sign at this grain. Set beside what the linear reading tells (0.398) it is small, and beside the learner's gap to a trained network it is very small. The far part's larger loss is elsewhere: in the unit of the record ([E87](grain_of_order_result.md): single tokens in random order keep 0.27 of what far context is worth to a network, whole runs of four 0.68).
* Shares of topics read from the field (`field_topics` in the development kernel, a softmax of linear readings: `IlmTheory/Topics.lean`, `IlmTheory/Bag.lean`) are a reading that is neither linear nor quadratic and is bounded; a saturated count read linearly is another, and cheaper. Both stay in development as candidates for the 4.8%.

## Limits

Kinds, not tokens (63 kinds by topic, for the far signs and for the next sign). One text. A plain count over a window, where the learner's field fades and its images are learned. Near signs are left out, so nothing here measures a term between a near sign and a far one. The fits are one pass with a fixed schedule; they are lower bounds, loose in the ways stated above.

## Cost

Six windows on one thread at the lowest priority: 124 minutes (1,160 to 1,370 seconds a window), under 3 GB.
