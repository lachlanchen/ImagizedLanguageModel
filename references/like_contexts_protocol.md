# E89: a sign blurred instead of dropped (registered protocol)

Registered 3 December 2026, before the test script was written and before any of its arms was run. E72 to E78 were known. No run made for this test has read beyond token 2²³ of the stream; the control's bits on the measured stretch are E78's, frozen on 3 December.

## Observation

The learner counts what followed a context. Its views of the last k signs back off by *dropping* the farthest sign: where the last three signs were not met together it falls to the last two, and everything the third sign said is lost. A comparison in development beside E85 found that 85% of the learner's gap to the trained network is at targets that no earlier pair of the passage gives away, and that there it is behind the network given only sixteen tokens: what it lacks most is the reading of a near context that was not met before ([result](shuffled_far_context_result.md)).

A count can belong to a neighbourhood of contexts instead of one context. Let the farthest sign of a view be known only by a few bits of where its vector lies (the side of a few random hyperplanes on which it falls), and let there be several such codes drawn independently, a view for each. Two signs with like vectors then share most of their cells. [`IlmTheory.Alike`](../formal/ilm_theory/IlmTheory/Alike.lean) says what such cells hold: on average every context's count weighted by its likeness to this one (`expected_cell_count`); an estimate whose error is at most the spread of the rates among the contexts joined (`estimate_error_le`); evidence at a context never met as soon as one context that was met is like it, where exact contexts give none (`evidence_exact_unmet`, `evidence_pos_of_like`); and, for a blurred sign, at least the evidence of the longer context and at most that of the shorter (`blurred_between`). One code alone is a partition into classes, all or nothing and transitive (`likeness_single_trans`); several codes grade likeness (`likeness_between`).

## The change

Sixteen more views (`like=` in `ilm/mixer_next.py`, the development copy of the library; with the option off it gives E78's frozen bits exactly, checked on the first 2²⁰ tokens). Eight codes of 3, 4, 5, 6, 3, 4, 5 and 6 bits of each sign's company vector (the vectors the learner's code of questions is built from; `like_codes(vectors, 8, [3, 4, 5, 6, 3, 4, 5, 6])`, seed 0). For each code two views: the last two signs exact and the third back by its code; the last sign exact and the second back by its code. Nothing else changes: everything else is E78's `tok_svec_reset`, the recipe E79 runs.

## Development

Bits per token against the same learner without the views, second half of the stream read ([`scripts/dev_like_contexts.py`](../scripts/dev_like_contexts.py); every arm and its difference in each million tokens in [`evidence/like_contexts/development.json`](evidence/like_contexts/development.json)).

The learner of counted views (no field), first 2²³ tokens, tables of 2²² cells:

| Views added | Difference | CPU |
|---|---:|---:|
| the same two places by the first six questions of the learner's own code (one hard class) | −0.014 | 1.07 |
| one code of 6 bits | −0.050 | 1.11 |
| one code of 3 bits | −0.053 | 1.19 |
| two codes of 3 bits | −0.081 | 1.26 |
| four codes of 3 bits (of 6 bits) | −0.109 (−0.097) | 1.36 |
| eight codes of 7, 6, 5, 4, 3 bits | −0.109, −0.116, −0.123, −0.130, −0.131 | 1.6 to 1.8 |
| **eight codes of mixed widths (the change)** | **−0.132** | 1.77 |
| eight codes of 3 bits, the third sign back only | −0.053 | 1.36 |
| eight codes of 3 bits, the second sign back only | −0.093 | 1.39 |
| with the fourth sign back as well (four codes of 6 bits) | −0.098 against −0.097 | |
| with views of two blurred signs as well (three designs) | −0.134 to −0.136 | 2.0 to 2.1 |
| a code of the image of the last three signs together, nothing exact | −0.001 | |

The gain of the change grows through the stream: −0.054, −0.071, −0.092, −0.107, −0.119, −0.129, −0.136, −0.144 in the eight millions of tokens. The hard class stays at −0.013.

The learner with the field (E78's `tok_svec_reset`), first 2²² tokens, against E78's frozen bits:

| Views added | In each million tokens | Second half | CPU | Peak memory |
|---|---|---:|---:|---:|
| four codes of 6 bits | −0.013, −0.021, −0.029, −0.034 | −0.032 | 1.12 | |
| **the change** | −0.021, −0.031, −0.040, −0.045 | **−0.042** | 1.27 | 4.03 GB (3.63) |

About a third of what the views give the learner of counted views remains beside the field, which already reads the same vectors linearly. The test differs from development by sixteen times the text. Every gain of the field kept between a half and nine tenths of its development size at that scale; this gain was still growing where development stopped.

## Arms

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | What it is |
|---|---|
| E78's `tok_svec_reset` (frozen) | the control: the learned field with a vector a scale, cleared at passage ends |
| E69's `tok_plain` (frozen) | for reference |
| **`tok_like`** | the control with the sixteen views |
| **`tok_one`** | the control with the two views of the first code alone (3 bits): one partition of the signs into eight classes |

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens; CPU-seconds and peak memory.

## Predictions

1. **Blurred signs help beside the field:** `tok_like` minus `tok_svec_reset` is at most −0.03 bits per token, the interval excluding zero.
2. **The gain does not fade:** over the last quarter of the stream (tokens 3·2²⁴ to 2²⁶) it is at least 0.8 of its size over the third quarter.
3. **Several codes, not a class:** the gain of `tok_like` over the control is at least 1.5 times the gain of `tok_one`, and `tok_like` minus `tok_one` has an interval excluding zero.
4. **Cost:** `tok_like` takes at most 1.4 times the control's CPU-seconds and at most 0.6 GB more at its peak.

## Decision

If 1 holds, views of blurred signs join the recipe of the next learner at the baseline's scale, and the article's second direction (the reading of a near context never met) states the registered gain. If 1 fails, the article says that counting over like contexts adds less than 0.03 bits per token to a learner that has the field. If 3 holds, the article says that several coarse codes carry the gain and a class does not; if 3 fails, it says that a class does as well.

## What is not done

No setting is changed after any number of this test is seen. Codes of the vectors the field learns while reading, views of two blurred signs, other places, other texts and other scripts are other tests. The arms run one after the other (a saved state and its successor do not fit on this machine's disk twice).

## Running

`python3 -W ignore scripts/e89_like_contexts.py tok_like`, then `... tok_one` (each resumes from `data/e89/<arm>_state` after a restart), then without an argument to assemble `references/evidence/e89_like_contexts/result.json`.
