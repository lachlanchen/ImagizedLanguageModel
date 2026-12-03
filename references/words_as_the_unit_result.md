# E88: is the word the unit of a network's far past? (result)

Run on 3 December 2026 as registered in [the protocol](words_as_the_unit_protocol.md); frozen in [`references/evidence/e88_words_as_the_unit/`](evidence/e88_words_as_the_unit/result.json) with the bits of every target in every condition and order. Script: [`scripts/e88_words_as_the_unit.py`](../scripts/e88_words_as_the_unit.py). It follows [E87](grain_of_order_result.md) and uses the network (MiniMind2-Small as released, forward only), the 800 cases of the network's own text and 400 of held-back Chinese Wikipedia, the eight targets a case and the frozen bits of [E85](shuffled_far_context_result.md). Nothing in E85's or E87's results changed.

**One of five predictions held. By the registered rule: the word is not the unit. What this network needs of a far token is its neighbours of any kind; the article keeps "short runs", and the far record of the next learner holds runs of a fixed length (E87's four).**

## What was done

The far part of a passage (everything farther back than the sixteen tokens before the first target) was cut into units that stay whole and are put in random order, four orders each, with the cuts placed in four ways:

* **W**: at the boundaries of words (jieba 0.42.1, default dictionary and mode; a cut at every boundary between tokens that is also a boundary between words);
* **WR**: at other places, with the same lengths (W's unit lengths in random order, laid along the far part);
* **C**: at the ends of clauses (after a token whose text ends in one of `，。！？；：、,.!?;:` or a line break, and around the tokens that open or close a record);
* **CR**: at other places, with the same lengths as C.

Before anything was scored the script checked on sixty cases of each text that the bytes of the tokens are the tokenizer's text, that every rearrangement keeps the tokens and the near window, and that W's cuts are word boundaries; it then scored the passage in order on forty cases of each text and compared with E85's frozen bits (largest difference 0.00002 bits a token on the own text, 0.00003 on Wikipedia; 0.001 allowed).

The units, counted before scoring:

| | units | a case | mean length in tokens | units of one token | tokens that stand in a unit of one |
|---|---|---|---|---|---|
| own text, words | 96,281 | 120 | 1.48 | 69% | 47% |
| own text, clauses | 14,266 | 18 | 9.98 | 1% | 0% |
| Wikipedia, words | 37,673 | 94 | 2.09 | 44% | 21% |
| Wikipedia, clauses | 6,148 | 15 | 12.82 | 1% | 0% |

The network's tokens are pieces of one to a few characters, and on its own text seven words in ten are one token.

The score is E85's and E87's: the share kept, (loss with sixteen tokens − loss in the condition) / (loss with sixteen tokens − loss with the passage in order), with the predictions of the four orders averaged in probability, and a 95% interval from 1,000 resamples of cases.

## The network's own text (800 cases; this text decides)

Far context is worth 1.549 bits per token (2.710 with the passage in order, 4.259 with sixteen tokens).

| cuts | share kept, four orders averaged | in a single order | bits per token |
|---|---|---|---|
| at word boundaries (W) | 0.504 (0.479–0.529) | 0.406 | 3.479 |
| elsewhere, the same lengths (WR) | 0.489 (0.466–0.514) | 0.330 | 3.501 |
| at clause ends (C) | 0.863 (0.842–0.884) | 0.790 | 2.921 |
| elsewhere, the same lengths (CR) | 0.870 (0.852–0.888) | 0.757 | 2.911 |
| single tokens (E85) | 0.268 | 0.171 | 3.844 |
| fixed runs of two, four, eight (E87) | 0.477, 0.683, 0.810 | 0.347, 0.566, 0.709 | |

Paired over cases, four orders averaged: cuts at word boundaries read 0.022 bits per token below cuts elsewhere (−0.004 to 0.047), which is 0.014 of what far context is worth; cuts at clause ends read 0.010 bits *above* cuts elsewhere (−0.010; interval −0.031 to 0.010).

## Text the network never read (400 cases of held-back Wikipedia)

Far context is worth 1.025 bits per token measured from sixteen tokens; half of that is not knowledge of the passage (E85's control), so the shares are given both ways.

| cuts | share kept, from sixteen tokens | from the control | in a single order |
|---|---|---|---|
| at word boundaries (W) | 0.864 (0.822–0.907) | 0.725 (0.645–0.804) | 0.749 |
| elsewhere, the same lengths (WR) | 0.819 (0.776–0.858) | 0.635 (0.552–0.704) | 0.657 |
| at clause ends (C) | 0.998 (0.972–1.022) | 0.995 | 0.930 |
| elsewhere, the same lengths (CR) | 1.008 (0.986–1.033) | 1.016 | 0.904 |

Paired over cases: word cuts read 0.046 bits per token below cuts elsewhere (0.015 to 0.074); clause cuts 0.011 above (−0.031 to 0.008).

## Predictions

| | prediction (own text, four orders averaged, unless said) | outcome |
|---|---|---|
| 1 | W − WR at least 0.10, the interval of the paired difference in bits above zero | **failed**: 0.014; 0.022 bits (−0.004 to 0.047) |
| 2 | W at least 0.50 | **held**: 0.504 (its interval, 0.479 to 0.529, reaches below the bar) |
| 3 | WR within 0.08 of E87's curve of whole runs at the mean length of W's units | **failed**: 0.489 against 0.386 read from the curve at 1.48 tokens |
| 4 | C at least 0.85 and C − CR at least 0.03 | **failed**: 0.863, and C − CR is −0.007 |
| 5 | on Wikipedia from the control, W − WR at least 0.10 | **failed**: 0.090 |

## Decision, by the registered rule

On the text that decides, W − WR is below 0.05 and the interval of the paired difference includes zero. **The word is not the unit**: what the network needs of a far token is its neighbours of any kind. The article says so and keeps "short runs"; the far record of the next learner holds runs of a fixed length, E87's four.

Prediction 3 failed, so **random cuts are not a fair stand-in for fixed cuts**, and the comparison is reported with that caveat. The caveat concerns how E88's numbers sit beside E87's, not the comparison of W with WR, which has the same lengths on both sides. Units of unequal length keep more than runs of equal length with the same mean: 0.489 against 0.386. The mean length of a unit is the wrong summary. Nearly half the tokens of the own text stand in a unit of one, but a quarter stand in units of two and more than a quarter in units of three or more; read token by token at the length of the unit each token stands in, E87's curve gives about 0.42, still below 0.489. So how much a rearrangement keeps is not a sum over its units of what units of that length keep.

## What else the numbers say

Three things, none of which changes the decision.

1. **In a single order the place of the cuts matters more.** One order of word units keeps 0.406 and one order of the same lengths cut elsewhere 0.330; for clauses 0.790 and 0.757. Averaged over four orders these differences fall to 0.014 and −0.007. A unit cut inside a word begins or ends with a fragment, and where units meet in random order the fragments form strings the network has never seen. That harms its reading of any one order. It does not change what the set of units holds, which is what the average over orders bounds (`IlmTheory.Orbit`).
2. **On text new to the network, word cuts keep somewhat more**, 0.864 against 0.819 from sixteen tokens and 0.725 against 0.635 from the control, and here the interval of the paired difference excludes zero (0.015 to 0.074 bits). The registered bar for that text was 0.10 from the control and the difference is 0.090. The units of that text are longer (2.09 tokens against 1.48), and three tokens in four stand in a unit of two or more.
3. **Clause ends do not matter at all.** A far part cut at clause ends keeps what one cut into pieces of the same lengths anywhere keeps, on both texts. On Wikipedia either keeps everything, measured either way: pieces of about thirteen tokens in random order are as good to this network as the passage.

So the large effect is the one E87 found, and it is got by cuts placed anywhere: from single tokens in random order to units of one and a half tokens in random order the share kept goes from 0.27 to 0.49. Placing those cuts at the boundaries of words adds 0.014 on the network's own text and 0.045 on text new to it.

## What it means for the learner

* The far record holds images of runs of a fixed length. A segmenter, or words found by counting ([E58](signs_above_the_character_result.md)), is not needed for it. This is the cheaper design: a run image is formed at a fixed stride, with no decision.
* The single-order result is a caution for a learner that *reads* its far record in some order: there, pieces that begin and end inside words cost. A record that is a sum has no junctions.
* Runs of unequal length kept more than equal runs of the same mean. A record with runs of two and of four together may hold more than either at the same number of images; that is a development question for the far part, not a registered result.

## Limits

One released network of one size, forward only, never shown rearranged text: shares are lower bounds on what a bag of the units holds. One segmenter, made for modern Chinese prose; its words are one convention, and where a token spans words the unit is larger than a word. The own text is text the network was trained on. Its words are short in tokens (seven in ten are one token), so on that text the test has little room: two thirds of all boundaries between tokens are cut in either condition. The targets were scored before, in E85; no setting was fitted to them.

## Cost

Thirty-two passes (four conditions, four orders, two texts): 26 minutes on two threads of this machine's processor (two hours allowed).
