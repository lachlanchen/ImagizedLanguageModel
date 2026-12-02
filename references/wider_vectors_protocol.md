# E75: wider vectors for the field (registered protocol)

Registered 2 December 2026, before the test script was written and before its arm was run. E72's result was known (the field lowers the loss by 0.139 bits per token); E73's first arm, the control of this test, had finished, and its result had not been assembled.

## Observation

The field of E72 and E73 superposes the signs' company vectors: 128 numbers each, 64 for what stands before a sign and 64 for what stands after (`neighbour_vectors(..., dim=64)`). In development the size of the vectors matters in both directions, while how far back the learned vectors' credit goes and a fifth, slower time scale hardly matter (first-principles note, section 7h). With vectors learned while reading, the field's capacity to tell contexts apart is its width.

## The change

The vectors are made twice as wide: 256 numbers, 128 for what stands before a sign and 128 for what stands after (`neighbour_vectors(..., dim=128)`, the same construction with more random directions). Everything else is E73's `tok_learn`: E64's settings for Chinese, tables of 2²² cells a view, the field at four time scales (0.5, 0.9, 0.98, 0.995) read by a shared unit and one for each of the 121 kinds of last sign (step 0.1), the vectors of the last 16 signs learned while reading (step 0.01). The readouts grow with the field (2.0 times the weights).

## Development

Bits per token on the first tokens of MiniMind's token stream (no development run has read beyond token 2²⁵), the learned field with its readouts by kind ([`scripts/dev_facts_at_scale.py`](../scripts/dev_facts_at_scale.py), arm `field100+gate7+learn16+dimD`):

| Tables, tokens read, measured on | 32 a side | 64 a side (E73) | 128 a side | 128 − 64 |
|---|---:|---:|---:|---:|
| 2²⁰ cells, the first 2²⁴ tokens, the second half | 5.2154 | 5.1423 | 5.0859 | −0.056 |
| 2²¹ cells, the first 2²⁵ tokens, the second half | | 4.8285 | 4.7900 | −0.039 |
| the same, the last eighth | | 4.5184 | 4.4737 | −0.045 |

CPU time 1.25 times that of 64 a side at 2²⁵ tokens. The gain shrank from the smaller tables to the larger by about a third; the test is one doubling further on.

## Arm

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | What it is |
|---|---|
| E73's `tok_learn` (frozen; its per-token bits are kept) | the learned field, 64 numbers a side |
| E72's `tok_field`, E69's `tok_plain` (frozen) | for reference |
| **`tok_wide`** | `tok_learn` with 128 numbers a side |

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens.

## Predictions

1. **Wider:** `tok_wide` minus `tok_learn` is at most −0.02 bits per token, the interval excluding zero.
2. **The gain does not fade:** over the last quarter of the stream (tokens 3·2²⁴ to 2²⁶) the gain is at least 0.8 of its gain over the third quarter.
3. **Cost:** at most 1.6 times `tok_learn`'s CPU-seconds and at most 7 GB at its peak.

## Decision

If 1 holds, the field's vectors are 128 numbers a side in the next learner at the baseline's scale (E74, registered after this result). If 1 fails, they stay at 64 a side.

## What is not done

No setting is changed after any number of this test is seen. The vectors' construction is the library's `neighbour_vectors` with `dim=128` and the same seed; only their width changes.

## Running

`python3 -W ignore scripts/e75_wider_vectors.py tok_wide` (resumes from `data/e75/tok_wide_state` after a restart), then without an argument, once E73's `tok_learn` is frozen, to assemble `references/evidence/e75_wider_vectors/result.json`.
