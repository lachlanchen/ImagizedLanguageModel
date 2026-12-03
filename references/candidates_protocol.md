# E90: a few candidates scored sign by sign (registered protocol)

Registered 3 December 2026, before any of its arms was run. E72 to E78 were known, and E89. No run made for this test has read beyond token 2²⁴ of the stream; the control's bits on the measured stretch are E78's, frozen on 3 December.

## Observation

The learner writes a sign as a path of yes-or-no questions and joins its views at each question. A join at a fork is told how much of each view's mass lies on each side. It is not told whether two views' mass inside a branch lies on the same signs, and the product of the two views sign by sign depends on exactly that ([`IlmTheory.Overlap`](../formal/ilm_theory/IlmTheory/Overlap.lean): `product_mass`, `product_odds_iff`, `join_misses_what_product_sees`). Measured with two counted views on this stream, the join fork by fork keeps 57 to 61% of what the product gains, on the learner's tree, on a tree by frequency and on a tree of random halves alike: 0.14 to 0.15 bits per token are lost to the forks ([`evidence/overlap_within_a_branch/result.json`](evidence/overlap_within_a_branch/result.json)).

The second observation is where the learner stands behind the trained network. Where the network's loss is under half a bit (a third of all tokens) the learner pays 1.12 bits, half of the whole difference between them ([`evidence/minimind_baseline/gap_by_position_in_passage.json`](evidence/minimind_baseline/gap_by_position_in_passage.json)). Development (below) says how far the change reaches into that: its gain is nearly level through a passage, where the network's lead grows fourfold, so the change is expected to give back what the forks lose and not what a long passage gives the network.

## The change

A part that forms the product sign by sign over a short list, and hands the learner what it finds as one more view at every question ([`ilm/candidates.py`](../ilm/candidates.py)).

* **Candidates.** The signs kept as followers of the last sign, of the last two and of the last three: lists of 64, 32 and 16. When a list is full the least counted follower gives way. There are 2²² places for contexts of two signs and 2²² for contexts of three; a context may stand in either of two places, and when both hold other contexts the one whose list has counted less gives way (`places=2`). One more candidate stands for "another sign".
* **Score.** For a candidate *y*: a bias; for each list a weight times log((count of *y* + ½)/(count of the list + (followers + 1)/2)), the weights chosen by which of the three lists have met their context; and the inner product of a field with a vector of *y* at each of four rates of fading. The field is a fading sum over the signs read in the passage (rates 0.5, 0.9, 0.98, 0.995, as E72; 64 numbers a rate), cleared where a passage ends. A sign read adds, scaled by √(1 − rate²): its vector; a vector of the pair it makes with the sign before it (2¹⁸ vectors, a pair finds its vector by a hash; `pairs=18`); and a vector of its own for that rate (`scale_vectors`). These are the three kinds of vector the learner's own field has since E73, E77 and E78. The scores go through a softmax over the candidates and "another sign".
* **Learning.** One gradient step of that softmax's loss after every sign: the candidates' vectors and biases (step 0.05), the weights (Adagrad, 0.05), and the three kinds of vector of the last sixteen signs read (step 0.02; the field moves with them).
* **What the learner is given.** At every question on the path of the sign that came, the candidates' mass on the yes side *m₁* and on the no side *m₀*. With *o* the part's mass for another sign, *r* the learner's probability of the answers so far and *b* the learner's bare estimate at the question, the view is (*m₁* + *o r b*)/(*m₁* + *m₀* + *o r*): the answer of the part completed by the learner ([`IlmTheory.Candidates`](../formal/ilm_theory/IlmTheory/Candidates.lean): `completed_sum`, `completed_answer`), a weighted mean of the candidates' own answer and the bare estimate (`view_between`) that says nothing new where no candidate lies below the question (`view_of_no_candidate`). It enters the join of E78's learner as one more input, stretched as the other inputs are. The masses at a question depend on the signs before and on the answers before it only.

Nothing else changes: the learner is E78's `tok_svec_reset`, the recipe E79 runs. `ilm/mixer_next.py` is bound by E89 and E89b and is not edited: the test script writes the kernel with the one input added from it by nine textual replacements, each of which must occur exactly once.

Related work. A short list scored by a network with the rest left to counts is Schwenk's (2007); a log-bilinear score of a context vector against a vector of each word is Mnih and Hinton's (2007); count features and a learned state trained under one softmax are Mikolov's (2011); the product of experts is Hinton's (2002). What is tested here is such a part as a view inside a one-pass learner of counted views, where the theorem says the fork-by-fork join is blind.

## Development

Bits per token against E78's frozen `tok_svec_reset`, second half of the stream read ([`scripts/dev_candidates_sign_by_sign.py`](../scripts/dev_candidates_sign_by_sign.py), [`scripts/dev_candidates_in_the_join.py`](../scripts/dev_candidates_in_the_join.py); every arm in [`evidence/candidates_sign_by_sign/`](evidence/candidates_sign_by_sign/)). "Outside" is a linear mixture of the completed part with the learner's frozen bits, one share for each state of the lists and each eighth of the largest candidate probability: the weakest join there is, and quick to run. "In the join" is the change.

First 2²² tokens:

| Lists (last sign, two, three) | Sign among the candidates | Candidates | Outside | In the join | CPU of the part, learner = 1 |
|---|---:|---:|---:|---:|---:|
| 16, 8, 4 | 62.3% | 19 | −0.070 | −0.094 | 0.13 |
| 32, 16, 8 | 68.7% | 36 | −0.085 | | 0.18 |
| 64, 32, 16 | 74.4% | 67 | −0.098 | −0.129 | 0.31 |
| 128, 32, 16 | 78.8% | 116 | −0.106 | | 0.43 |
| 128, 16, 8 | 78.0% | 113 | −0.099 | | 0.42 |
| 16, 8, 4, no field (counts alone) | 62.3% | 19 | −0.025 | | 0.01 |
| 64, 32, 16, no field | 74.4% | 67 | −0.028 | −0.055 | 0.06 |
| 16, 8, 4, vectors of 128 numbers a rate | | | −0.075 | | 0.24 |
| 32, 16, 8, vectors of 128 numbers a rate | | | −0.091 | | 0.34 |
| 16, 8, 4, and the last 32 signs of the passage as candidates | 68.1% | 41 | −0.067 | | 0.18 |
| 16, 8, 4, the vectors of the signs read not learned | | | −0.030 | | |
| 64, 32, 16, and a vector for each pair of neighbouring signs | 74.4% | 67 | −0.112 | | 0.30 |
| 64, 32, 16, and a vector of each sign for each rate | 74.4% | 67 | −0.105 | | 0.35 |
| **64, 32, 16, two places a context, pair vectors, a vector a rate (the change)** | 74.6% | 67 | −0.122 | **−0.154** | 0.36 |
| 64, 32, 16, beside E69's plain learner (no field in the learner) | 74.4% | 67 | −0.174 | | |

In the join with lists of 64, 32, 16 (one place a context, no pair vectors, one vector a sign) the difference in each eighth of the stream is −0.115, −0.119, −0.125, −0.128, −0.131, −0.130, −0.128, −0.128; with the same lists and no field it is −0.089, −0.069, −0.062, −0.058, −0.057, −0.056, −0.053, −0.053. The lists alone, a product of three counted views sign by sign with memory of their own, give 0.055; the field's scoring of each candidate adds 0.074, a little over half of the whole. With the change the eighths are −0.120, −0.132, −0.142, −0.147, −0.152, −0.154, −0.154, −0.156 (the loop of the test's own script, [`scripts/e90_candidates.py`](../scripts/e90_candidates.py), run on 2²² tokens with nothing saved; 761 CPU-seconds for the part and the learner together where the learner alone took 561, peak 5.1 GB). The CPU column is the part's CPU-seconds in the run that gave the row's number over the learner's 561 at this length; the runs shared the machine, so it is good to a tenth. Steps of the candidates' vectors from 0.02 to 0.1 with steps of the signs' vectors from 0.01 to 0.05 give −0.064 to −0.070 outside with the short lists; (0.2, 0.05) gives −0.041.

First 2²⁴ tokens, lists of 64, 32, 16 with one place a context, no pair vectors and one vector a sign: −0.113 in the join (eighths −0.122, −0.129, −0.126, −0.122, −0.119, −0.115, −0.111, −0.109) and −0.083 outside (−0.087, −0.098, −0.096, −0.092, −0.089, −0.085, −0.081, −0.078). The gain falls as the stream grows, and the reason was measured apart: in the second half of 2²⁴ tokens a context of three signs has been met before at 72.9% of places and is still in its place at 62.3% (at 2²² tokens 59.2% and 55.0%); with two places a context it is in a place at 67.8% ([`scripts/dev_contexts_kept_in_place.py`](../scripts/dev_contexts_kept_in_place.py), [`evidence/candidates_sign_by_sign/contexts_kept_in_place.json`](evidence/candidates_sign_by_sign/contexts_kept_in_place.json)). Two places a context, outside, at 2²⁴: −0.101 (eighths −0.089, −0.105, −0.106, −0.105, −0.104, −0.101, −0.100, −0.098). The pair vectors and the vector a rate were not run at 2²⁴, and the change was not run in the join beyond 2²² tokens.

By place in the passage (in the join, 2²² tokens, one place a context) the gain is 0.08 bits per token at the first four tokens and 0.12 to 0.13 from the fifth to beyond the 256th; by the learner's own loss it is 0.05 where the learner pays under half a bit, 0.13 to 0.17 between half a bit and eight bits, and 0.09 above.

At 2²² tokens the same learner gained 0.042 from the blurred views of E89 in development (0.032 in the registered test over 2²⁶) and 0.017 from first-occurrence counts.

## Arms

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | What it is |
|---|---|
| E78's `tok_svec_reset` (frozen) | the control: the learned field with a vector a scale, cleared at passage ends |
| E69's `tok_plain` (frozen) | for reference |
| **`tok_cand`** | the control with the view of the candidates' part |
| **`tok_cand_counts`** | the same with the part's field left out: the same lists, in the same places, scored by their counts alone |

The second arm says what the lists themselves add to a learner that already counts those contexts (more memory for the same contexts, and a product of three counted views sign by sign); what `tok_cand` gains beyond it is the field's scoring of each candidate.

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens; CPU-seconds and peak memory. Reported besides: how often the sign that came was a candidate, the part's own bits there, and the difference from the control where it was and was not.

## Predictions

1. **Candidates help beside the field:** `tok_cand` minus `tok_svec_reset` is at most −0.10 bits per token, the interval excluding zero.
2. **The gain does not fade:** over the last quarter of the stream (tokens 3·2²⁴ to 2²⁶) it is at least 0.8 of its size over the third quarter.
3. **The scoring carries it, not the lists:** the gain of `tok_cand` over the control is at least twice the gain of `tok_cand_counts`, and `tok_cand` minus `tok_cand_counts` has an interval excluding zero.
4. **Cost:** `tok_cand` takes at most 1.8 times the control's CPU-seconds and at most 2.6 GB more at its peak (the part's tables and vectors are 1.81 GB; the expected ratio is 1.6, from 742 CPU-seconds for each 2²² tokens against the control's 501, and the saving of the part's lists after every 2²² tokens, which the development runs did not do).

## Decision

If 1 holds, the candidates' part joins the recipe of the next learner at the baseline's scale, and the article states the registered gain with the theorem of the fork. If 1 fails, the article says that a product formed sign by sign over a short list adds less than 0.10 bits per token to a learner that has the field. If 3 holds, the article says that the gain is the scoring of each candidate by the field; if 3 fails, that longer memories of the counted contexts carry it.

## What is not done

No setting is changed after any number of this test is seen. Every setting was chosen on the first 2²⁴ tokens, as set out above. Longer lists, wider vectors, larger tables of contexts, candidates from the passage, other texts and other scripts are other tests. The prediction of the first arm rests on a run in the join at 2²² tokens and on runs outside it at 2²⁴; how the gain changes over two further doublings of the text is what the test measures. The part is trained on its own loss and the learner on its own; training the part through the learner's loss is another test. The kernel written for this test reads and does not write. The arms run one after the other.

## Running

`python3 -W ignore scripts/e90_candidates.py tok_cand`, then `... tok_cand_counts` (each resumes from `data/e90/<arm>_state` after a restart), then without an argument to assemble `references/evidence/e90_candidates/result.json`. On this machine the arms run one after the other on one core, after E89 and before E89b. `... check` (not part of the test) shows on 2¹⁸ tokens that a resumed arm gives the bits of an arm run through and that the masses handed over at a question do not change with the answer.
