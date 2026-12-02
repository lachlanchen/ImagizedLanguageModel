# E73: the signs' vectors learned while reading (registered protocol)

Registered 2 December 2026, before the test script was written, before any of its arms was run, and before E72's result was assembled (E72's first arm had finished and its second was running; neither arm's numbers had been looked at).

## Observation

The field of E72 superposes fixed vectors: each sign's company in the first 6.5 million tokens, computed before reading and never changed. What the readouts learn about a region of the field is shared by all the contexts in that region, but the regions are drawn by company, which is not what prediction needs: two signs with the same neighbours may say different things about what comes twenty signs later. E72's protocol left "vectors learned while reading" as another test.

## The change

The vectors learn while the learner reads (`field_learn=16`, `field_vector_rate=0.01` in `ilm/mixer.py`). After each sign, what the readouts at every question of its path would have wanted of the field (the sum of each question's error times the readouts' weights) is carried back through the normalisation of each time scale's block and given, as one step of 0.01, to the vectors of the last 16 signs, each weighted at each scale by its share in the field (the decay raised to its age). Changing one sign's vector moves the field by exactly its share times the change (`IlmTheory.Field.field_moves_with_one_vector`), so the step is the gradient of the readouts' loss with respect to the vectors, kept to the last 16 places of each share. Nothing is learned from a sign before it has been predicted; one pass; with the option off the library is bit-identical to the one that ran E72 (checked for the plain learner, the passage superposed, the field with its readouts by kind, compact cells, reading and writing).

## Development

Bits per token on the first tokens of MiniMind's token stream (no development run has read beyond token 2²⁵), the field with its 128-kind readouts as in E72 ([`scripts/dev_facts_at_scale.py`](../scripts/dev_facts_at_scale.py), arms `field100+gate7` and `field100+gate7+learnK_R`):

| Tables, tokens read, measured on | Plain learner | Field, fixed vectors | Field, vectors learned | Learned − fixed |
|---|---:|---:|---:|---:|
| 2²⁰ cells, the first 2²⁴ tokens, the second half | 5.7425 | 5.4255 | 5.1423 | −0.283 |
| the same, the last eighth | 5.6963 | 5.3617 | 5.0734 | −0.288 |
| 2²¹ cells, the first 2²⁵ tokens, the second half | 5.2009 | 5.0156 | 4.8285 | −0.187 |
| the same, the last eighth | 4.9252 | 4.7229 | 4.5184 | −0.205 |

With learned vectors the field's gain over the plain learner is twice what it was with fixed ones (−0.372 against −0.185 at 2²⁵ tokens), and within each run the gain grows as the text goes on. It shrinks from the smaller tables to the larger (−0.283 to −0.187), as every gain of the last two days has; the test is one doubling further on. The extra CPU time was 5% (1,682 against 1,595 CPU-seconds).

The step size hardly matters (on 2²⁴ tokens, second half: 0.003 gives 5.1465, 0.01 gives 5.1423, 0.03 gives 5.1415). E69 showed that development early in the stream with small tables can overstate a gain two to three times; the predictions below are set at about a third of the development gain at 2²⁵ tokens.

## Arms

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; E72's settings (E64's for Chinese, tables of 2²² cells a view, the field at four rates with its shared readout and one for each of about 128 kinds of last sign, step 0.1). Measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | What it is |
|---|---|
| E72's `tok_field` (frozen; its per-token bits are kept) | the field with fixed vectors |
| E72's `tok_field_bag` (frozen) | the same with the passage superposed |
| E69's `tok_plain` (frozen) | the learner as in E64 |
| **`tok_learn`** | `tok_field` with the vectors learned while reading |
| **`tok_learn_bag`** | `tok_field_bag` with the vectors learned while reading |

E72's and E69's arms are used as frozen: with the new option off the library computes them bit for bit as before.

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens.

## Predictions

1. **The vectors learned:** `tok_learn` minus `tok_field` is at most −0.06 bits per token, the interval excluding zero.
2. **With the passage superposed:** `tok_learn_bag` minus `tok_field_bag` is at most −0.05, the interval excluding zero.
3. **The gain does not fade:** over the last quarter of the stream (tokens 3·2²⁴ to 2²⁶) the gain of learning the vectors is at least 0.8 of its gain over the third quarter.
4. **Cost:** each arm takes at most 1.5 times the CPU-seconds of its E72 counterpart and at most 4.5 GB at its peak.

## Decision

If 1 and 2 hold, the field with vectors learned while reading (and E72's readouts) joins the settings of the next learner at the baseline's scale: E70's settings with it, over all 298.8 million tokens, its slice and its join with MiniMind, registered separately. If 1 fails, the field keeps its fixed vectors, and what learned vectors gave in development is put down to small tables early in the stream.

## What is not done

No setting is changed after any number of this test is seen. Only the vectors of the field learn; the code of questions (built from the company vectors) and the views stay as they are. Credit to signs more than 16 places back, a learned decay, and vectors for the passage superposed by counts are other tests.

## Running

`python3 -W ignore scripts/e73_vectors_learned.py tok_learn` and `... tok_learn_bag` (an arm whose bits are saved is not run again; an arm resumes from its saved state after a restart), then without an argument, after E72's arms are frozen, to assemble `references/evidence/e73_vectors_learned/result.json`.
