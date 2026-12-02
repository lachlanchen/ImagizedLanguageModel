# E78: a vector for each sign at each time scale (registered protocol)

Registered 2 December 2026, before the test script was written and before any of its arms was run. E72, E73, E75 and E76 were known. E74 (the learned field over all of MiniMind's text) was running and E77 (pairs of signs with vectors of their own), the control of this test, had not started; neither's result had been seen.

## Observation

The field keeps one learned vector for each sign and adds it to every time scale alike. What a sign should leave behind for the next few signs (what kind of word it is) and for the next few hundred (what the passage is about) are different things, and one vector has to serve both. With one number for a sign, how its weight divides among the time scales is the same for every sign whatever the readout (`IlmTheory.Field.shared_vector_same_division`); with a number for each scale two signs can divide themselves differently, which no readout of one number a sign reproduces (`scale_vectors_divide_freely`). Wider vectors helped at every width tried (E75, E76), which says the vectors are short of room.

## The change

Every sign has a vector of its own for each time scale (`field_scale_vectors=True` in `ilm/mixer.py`). All of a sign's vectors start from its one company vector; each then takes only the steps that its own scale's block of the field asks for. The pairs' vectors stay shared across the scales. Everything else is E77's `tok_pairs`. The memory added is three more vectors a sign (6,400 signs, 512 numbers: 79 MB). With the option off the library is bit-identical to the one that ran E72 to E76 (checked for the plain learner, the learned field read by kind, and the learned field read through each sign's gains with pairs and triples, cleared at passage ends; reading and writing).

A second arm adds one further change: the field is cleared at each passage's end (`field_reset=True`), so that what a passage left does not colour the next.

## Development

Bits per token on the first 2²⁴ tokens of MiniMind's token stream, tables of 2²⁰ cells, second half (no development run has read beyond token 2²⁵); the learned field read through each sign's gains with pairs of signs ([`scripts/dev_facts_at_scale.py`](../scripts/dev_facts_at_scale.py), arms `field100+learn16+sgain+pairs18` with `+dim256`, `+svec`, `+reset`; block means in [`evidence/minimind_baseline/development_arms_at_scale.json`](evidence/minimind_baseline/development_arms_at_scale.json)):

| Vectors | One vector a sign | A vector a scale | Difference | Cleared at passage ends as well |
|---|---:|---:|---:|---:|
| 64 numbers a side, second half | 5.0641 | 5.0124 | −0.052 | 4.9907 (−0.022 more) |
| 64 a side, by stretches of 4.2 million tokens | 5.8351, 5.2804, 5.1190, 5.0091 | 5.8033, 5.2343, 5.0684, 4.9564 | −0.032, −0.046, −0.051, −0.053 | 5.7946, 5.2190, 5.0485, 4.9329 |
| 256 a side, second half | 4.9335 | 4.8974 | −0.036 | not run |
| 256 a side, by stretches | 5.7879, 5.1913, 4.9993, 4.8677 | 5.7626, 5.1597, 4.9643, 4.8305 | −0.025, −0.032, −0.035, −0.037 | |
| CPU-seconds, 256 a side | 2,247 | 2,320 | | |

Tried beside it in development and not taken: a fifth, slower time scale with its own vectors (5.0309, worse than 5.0124); the gains of the last two signs multiplied (5.0504 against 5.0641, −0.014); and attention, in which the last sign's query against each earlier sign's key sets the weights of a superposition of the last 64 signs (first design 5.0789, worse, at 1.7 times the CPU; second design −0.003 at three quarters of the stream, at 1.3 times the CPU).

The test differs from development by four times the text and four times the tables. Every gain of the field so far kept between a half and nine tenths of its development size at that scale, and this one grew through the development stream. The predictions ask for a little over half.

## Arms

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | What it is |
|---|---|
| E77's `tok_pairs` (frozen once E77 has run) | the learned field, 256 numbers a side, read through each sign's gains, with pairs of signs |
| E76's `tok_gain`, E69's `tok_plain` (frozen) | for reference |
| **`tok_svec`** | `tok_pairs` with a vector for each sign at each time scale |
| **`tok_svec_reset`** | `tok_svec` with the field cleared at each passage's end |

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens; CPU-seconds and peak memory.

## Predictions

1. **A vector a scale helps:** `tok_svec` minus `tok_pairs` is at most −0.02 bits per token, the interval excluding zero.
2. **The gain does not fade:** over the last quarter of the stream (tokens 3·2²⁴ to 2²⁶) it is at least 0.8 of its size over the third quarter.
3. **Clearing the field helps on top:** `tok_svec_reset` minus `tok_svec` is at most −0.008 bits per token, the interval excluding zero.
4. **Cost:** each arm at most 1.15 times `tok_pairs`' CPU-seconds, and at most 0.4 GB more at its peak.

## Decision

If 1 holds, a vector for each sign at each time scale joins the next learner at the baseline's scale. If 3 holds, so does clearing the field at passage ends. If 1 fails, the field keeps one vector a sign.

## What is not done

No setting is changed after any number of this test is seen. Vectors for each scale for the pairs as well (four times a table of 1 GB), the gains of the last two signs, and attention are other tests.

## Running

`python3 -W ignore scripts/e78_scale_vectors.py tok_svec` and `... tok_svec_reset` (each resumes from `data/e78/<arm>_state` after a restart), once E74 has finished (memory); they may run beside E77's arm. Then, once E77's `tok_pairs` is frozen, without an argument to assemble `references/evidence/e78_scale_vectors/result.json`.
