# E77: pairs of signs with meaning images of their own (registered protocol)

Registered 2 December 2026, before the test script was written and before its arm was run. E72, E73 and E75 were known; E74 (the learned field over all of MiniMind's text) and E76 (the field read through each sign's gains, 256 numbers a side), the control of this test, were running; neither's result had been seen.

## Observation

The field superposes one learned vector per sign. MiniMind's signs are byte-pair tokens: pieces of words, and a Chinese word is often two of them. A word's meaning is not the sum of its pieces' meanings, and the field can only add pieces. The owner's picture puts a meaning image at every layer of signs (parts, glyph, word, page); the field has had one layer.

## The change

Every pair of neighbouring signs also adds a vector of its own to the field (`field_pairs=18` in `ilm/mixer.py`): the pair (previous sign, this sign) is hashed into a table of 2¹⁸ vectors of the field's width, which start at zero and are learned while reading exactly as the signs' vectors are (the vectors of the last 16 places take one step along what the readouts wanted of the field, each by its share). The field is then the field of the signs plus the field of the pairs (`IlmTheory.Field.field_add`), and a pair's vector moves it by exactly its share (`field_moves_with_one_vector`, the pairs being the signs). Everything else is E76's `tok_gain`. With the option off the library is bit-identical to the one that ran E72 to E76 (checked for the plain learner, the passage superposed, the learned field read by kind, cleared at passage ends, through each sign's gains, and compact cells; reading and writing).

## Development

Bits per token on the first 2²⁴ tokens of MiniMind's token stream, tables of 2²⁰ cells, second half (no development run has read beyond token 2²⁵), the learned field read through each sign's gains with vectors of 64 numbers a side ([`scripts/dev_facts_at_scale.py`](../scripts/dev_facts_at_scale.py), arms `field100+learn16+sgain` and `...+pairs18`; block means in [`evidence/minimind_baseline/development_arms_at_scale.json`](evidence/minimind_baseline/development_arms_at_scale.json)):

| | Without pairs | With pairs (2¹⁸) | Difference |
|---|---:|---:|---:|
| second half | 5.2060 | 5.0641 | −0.142 |
| last eighth | 5.1404 | 4.9874 | −0.153 |
| by stretches of 4.2 million tokens | 5.9029, 5.3909, 5.2527, 5.1593 | 5.8351, 5.2804, 5.1190, 5.0092 | growing |
| CPU-seconds | 1,015 | 1,016 | |

The test differs from development in two ways that may shrink the gain: twice the text and four times the tables (every gain so far kept between a third and all of its development size at the larger scale), and vectors four times as wide (256 a side), which may already hold part of what pairs add. The predictions ask for about a quarter of the development gain.

## Arm

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | What it is |
|---|---|
| E76's `tok_gain` (frozen once E76 has run) | the learned field, 256 numbers a side, read through each sign's gains |
| E75's `tok_wide`, E69's `tok_plain` (frozen) | for reference |
| **`tok_pairs`** | `tok_gain` with pairs of signs adding vectors of their own (2¹⁸) |

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens; CPU-seconds and peak memory.

## Predictions

1. **Pairs help:** `tok_pairs` minus `tok_gain` is at most −0.04 bits per token, the interval excluding zero.
2. **The gain does not fade:** over the last quarter of the stream (tokens 3·2²⁴ to 2²⁶) it is at least 0.8 of its size over the third quarter.
3. **Cost:** at most 1.2 times `tok_gain`'s CPU-seconds, and at most 1.5 GB more at its peak.

## Decision

If 1 holds, pairs of signs with vectors of their own join the next learner at the baseline's scale, with whichever readout E76 decides. If 1 fails, the field keeps one layer of signs.

## What is not done

No setting is changed after any number of this test is seen. Longer runs of signs (three and more), and pairs read by counts instead of vectors, are other tests.

## Running

`python3 -W ignore scripts/e77_pair_vectors.py tok_pairs` (resumes from `data/e77/tok_pairs_state` after a restart), once E76's arm is frozen and there is memory for it beside whatever else runs; then without an argument to assemble `references/evidence/e77_pair_vectors/result.json`.
