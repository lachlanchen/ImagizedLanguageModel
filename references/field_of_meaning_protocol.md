# E72: a field of meaning images, read by learned units (registered protocol)

Registered 2 December 2026, before the test script was written and before any of its arms was run.

## Observation

The view mixer is as good as MiniMind on the last sixteen tokens; the network's lead is made further back, in passages with no twin earlier in the text: it is generalisation ([first principles, sections 7f to 7h](first_principles_of_efficient_language_learning.md)). Counted views cannot generalise, because a count belongs to one context: classes of contexts (+0.018), classes of a passage's meaning vector (−0.021), the passage's evidence split by the kind of last sign (−0.058 against −0.144 unsplit) all fell short. The passage superposed by counts helped steadily but little at scale ([E69](passage_superposed_result.md): −0.054 bits per token).

## The change

A field of the signs' vectors, read by learned units (`field_vectors=`, `field_scales=`, `field_rate=`, `field_gate_depth=` in `ilm/mixer.py`):

* every sign read adds its vector (its company, `neighbour_vectors`, 64 numbers, of length one) to a field that decays at four rates, 0.5, 0.9, 0.98 and 0.995 (about 2, 10, 50 and 200 signs): a bank of leaky integrators. The field is the superposition of the signs' vectors weighted by the decay raised to their age, linear in them and bounded whatever the text (`IlmTheory.Field`);
* at every question of the code a linear unit reads the field, each rate's block normalised to length one, and a second linear unit, one for each kind of last sign (its branch at depth 7 of the code: about 128 kinds), reads it too; their sum, added to the bare estimate, is one more input of the joining units; after the answer both take one step of 0.1 down their logistic loss. Each unit's problem is convex on bounded inputs, so the regret bound of `IlmTheory.Mixer.unit_within_best_fixed_weights` applies.

With these options off the library is bit-identical to the one that ran E64 to E69 (checked for both settings, with the passage superposed, with compact cells, for families, for reading, frozen reading, writing and a saved state continued).

## Development

Bits per token against the plain learner on the same tokens ([`scripts/dev_facts_at_scale.py`](../scripts/dev_facts_at_scale.py); block means in [`evidence/minimind_baseline/development_arms_at_scale.json`](evidence/minimind_baseline/development_arms_at_scale.json)):

| Tables, tokens read, measured on | The field, shared readout | with a readout for each of about 32 kinds of last sign | for each of about 128 kinds |
|---|---:|---:|---:|
| 2²⁰ cells, the first 2²⁴ tokens, the last 4.2 million | −0.156 | −0.267 | −0.330 |
| 2²¹ cells, the first 2²⁵ tokens, the second half | −0.091 | −0.150 | not run |

The gain shrinks as the tables grow and as the text moves on (E69's lesson); with 2²¹ cells it no longer grew with the text. With the readouts by kind it is about two thirds larger. Development also showed: a step of 0.3 no better than 0.1; vectors by the passages a sign stands in, or both kinds side by side, worse than company alone; the field and the passage superposed together −0.229 against −0.156 and −0.144 alone (2²⁰ cells). The readouts' weights are kept in single precision (the same numbers to four decimals on a check of 400,000 tokens).

## Arms

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; E64's settings for Chinese, tables of 2²² cells a view, as in E69. Measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens). No development run of the field has read beyond token 2²⁵.

| Arm | What it is |
|---|---|
| E69's `tok_plain` (done; its per-token bits are kept) | the learner as in E64 |
| E69's `tok_bag` (done) | with the passage superposed |
| **`tok_field`** | with the field and its two readouts |
| **`tok_field_bag`** | with the field and the passage superposed |

E69's arms are used as they were frozen: the computation of `tok_plain` and `tok_bag` is the same with the present library (checked bit-identical with the new options off).

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens.

## Predictions

1. **The field:** `tok_field` minus `tok_plain` is at most −0.10 bits per token, the interval excluding zero.
2. **On top of the superposition:** `tok_field_bag` minus `tok_bag` is at most −0.08, the interval excluding zero.
3. **The gain does not fade:** over the last quarter of the stream (tokens 3·2²⁴ to 2²⁶) the field's gain is at least 0.8 of its gain over the third quarter.
4. **Cost:** each arm takes at most twice the CPU-seconds of E69's `tok_plain` and at most 4 GB at its peak.

## Decision

If 1 and 2 hold, the field with its readouts joins the settings of the next learner at the baseline's scale (with the memory used better, E68), whose slice and join with MiniMind are then registered. If 1 fails, the field stays an option, and generalisation is left to a trained network (E66, E71).

## What is not done

No setting is changed after any number of this test is seen. The field's vectors are fixed before reading (company from the first 6.5 million tokens); vectors learned while reading are another test.

## Running

`python3 -W ignore scripts/e72_field_of_meaning.py tok_field` and `... tok_field_bag` (an arm whose bits are saved is not run again), then without an argument to assemble `references/evidence/e72_field_of_meaning/result.json`.
