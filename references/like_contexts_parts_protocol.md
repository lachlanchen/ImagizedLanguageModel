# E89b: what the gain of the blurred views is made of (registered addendum to E89)

Registered 3 December 2026, after E89 was registered and while its first arm was running: no number of E89 on its measured stretch had been seen (its log had been read up to the step that ends at token 25.2 million; the measured stretch begins at token 33.6 million, and the log was not opened again before this protocol was committed). The script of this addendum was written after this protocol.

## Observation

E89 adds sixteen counted views in which the farthest sign of a context is known by a few bits of where its company vector lies, and compares them with one such code. It has no arm that tells *why* such views help. Three things could:

1. **More views.** Sixteen more views are sixteen more tables for a learner whose tables are full (at E78's settings a view keeps 2²² cells and the text asks for many times more, so a context loses its counts to another), and sixteen more inputs to the units that join the views. Neither needs the far sign to be blurred: the sign could as well be kept exactly, or dropped.
2. **Blurring.** A cell that joins several contexts has more answers than the cell of one context and is more specific than the cell of the shorter context: a resolution between the two ([`IlmTheory.Price`](../formal/ilm_theory/IlmTheory/Price.lean): joining contexts lowers what a count pays, `merged_price_le`, and costs what the code forgets, `blurred_within_gap_and_price`). This needs no likeness: any partition of the signs does it.
3. **Likeness.** The contexts joined are alike, so the joined cell forgets less ([`IlmTheory.Alike`](../formal/ilm_theory/IlmTheory/Alike.lean), `estimate_error_le`).

Controls run in development after E89 was registered ([`scripts/dev_like_contexts.py`](../scripts/dev_like_contexts.py), arms `kexact`, `kconst`, `krandom`, `krandom1`, `klearned`; the learner of counted views, first 2²³ tokens, tables of 2²² cells; bits per token against the same learner without the views, second half of the stream; all in [`evidence/like_contexts/development.json`](evidence/like_contexts/development.json)). The same sixteen views, the same two places, only the codes differ:

| The far sign of each view is | Difference | In each million tokens |
|---|---:|---|
| kept exactly (every code the sign itself: sixteen more tables of the two exact contexts, each hashed its own way) | −0.076 | −0.004, −0.018, −0.036, −0.051, −0.064, −0.073, −0.080, −0.089 |
| dropped (every sign the same code: sixteen more tables of the two shorter contexts) | −0.084 | −0.015, −0.025, −0.044, −0.058, −0.071, −0.080, −0.088, −0.096 |
| blurred at random (codes cut from vectors drawn at random: random partitions of the signs) | −0.121 | −0.046, −0.062, −0.082, −0.096, −0.109, −0.118, −0.125, −0.133 |
| blurred by company (E89's change) | −0.132 | −0.054, −0.071, −0.092, −0.107, −0.119, −0.129, −0.136, −0.144 |
| blurred by the vectors E74 learned over the whole stream (looks ahead: a bound) | −0.148 | −0.065, −0.086, −0.107, −0.122, −0.134, −0.145, −0.152, −0.160 |

A blurred sign is better than the sign kept and than the sign dropped, in the same views. But most of what the sixteen views give, and all of its growth through the stream, is given by sixteen more views of either end: 0.084 of 0.132. Blurring at random adds a steady 0.037 to the better end (0.031 to 0.038 in each million tokens), and the likeness of the company vectors a steady 0.011 (0.008 to 0.011). One code alone: at random −0.049, by company −0.053. On Chinese characters (E64's Wikipedia text, [`scripts/dev_like_shape.py`](../scripts/dev_like_shape.py), validation split) the sixteen views give −0.084 bits per character with random partitions, −0.093 with codes of company and −0.094 with codes cut from the printed pictures of the characters.

Beside the learned field (E89's arm and the same three controls on the first 2²² tokens, against E78's frozen bits on the second half; arms `f_k23mix`, `f_kexact`, `f_kconst`, `f_krandom`):

| The far sign of each view is | Difference | In each million tokens |
|---|---:|---|
| kept exactly | −0.024 | +0.001, −0.010, −0.021, −0.028 |
| dropped | −0.028 | −0.003, −0.013, −0.024, −0.031 |
| blurred at random | −0.036 | −0.016, −0.025, −0.033, −0.038 |
| blurred by company | −0.042 | −0.021, −0.031, −0.040, −0.045 |

There more views give 0.028 of the 0.042 (two thirds), blurring 0.008 and likeness 0.007: beside the field the last two are of one size. Standard errors of these differences are 0.0004 to 0.0007 bits.

E89's arms read sixteen times the development text beside the field at the same table size, so the share of more cells there is expected to be larger still.

## Arms

As E89: the first 2²⁶ tokens of MiniMind's token stream read once; measured on tokens 2²⁵ to 2²⁶; everything but the codes is E89's `tok_like` (E78's `tok_svec_reset` with sixteen more views at the same two places).

| Arm | The eight codes |
|---|---|
| E78's `tok_svec_reset` (frozen) | none: the control |
| E89's `tok_like` (frozen when E89 is assembled) | 3, 4, 5, 6, 3, 4, 5, 6 bits of the company vector |
| **`tok_random`** | 3, 4, 5, 6, 3, 4, 5, 6 bits of a vector drawn at random for each sign (standard normal, `numpy.random.default_rng(99)`, the shape of the company vectors; cut by `like_codes` with seed 0 as in E89) |
| **`tok_const`** | every sign the code 0: the far sign dropped (sixteen more tables of the last two signs and of the last sign) |
| **`tok_exact`** | the sign itself: the far sign kept (sixteen more tables of the last three signs and of the last two), each hashed its own way |

They run in this order.

## Measure

As E89: bits per token over tokens 2²⁵ to 2²⁶, differences token by token, 95% intervals over blocks of 512 tokens; CPU-seconds and peak memory. The gain of an arm is the control's loss less the arm's. Three parts of E89's gain: *more views* = the larger of the gains of `tok_exact` and `tok_const`; *blurring* = the gain of `tok_random` less that; *likeness* = the gain of `tok_like` less the gain of `tok_random`.

## Predictions

1. **More views are the larger part.** The better of `tok_exact` and `tok_const` gains at least half of what `tok_like` gains.
2. **Blurring adds to either end.** `tok_random` is below `tok_exact` and below `tok_const`, each with a 95% interval that excludes zero.
3. **Likeness is there, and it is the smaller part of the whole.** `tok_like` is below `tok_random` with a 95% interval that excludes zero, by at most a quarter of what `tok_like` gains.

The processor time and peak memory of each arm are reported; they are not predicted here (E89's fourth prediction is about the cost of such views).

## Decision

The article states E89's gain as its three parts, whatever they are. If 1 holds it says that most of what the views give at this table size is what as many more views of the kept or of the dropped sign give. If 2 holds, a blurred sign is better than the sign kept or dropped and the views stay in the recipe of the next learner at scale (E89's decision); if 2 fails, they do not join it, whatever E89's first prediction says, and the tables are made larger instead. If 3 fails because likeness is more than a quarter, the article says so and codes of likeness become the next thing to improve; if it fails because the interval includes zero, the article says that likeness adds nothing measurable beside the field. Whether larger tables with no new view would give the first part is not decided here: E79's two table sizes on the whole text and a development arm speak to it.

## What is not done

No setting is changed after any number of E89 or of this addendum is seen. Other table sizes (E79 runs two on the whole text), codes from learned vectors, and Chinese characters are other tests. The arms run one after the other after E89's arms (disk); about nine CPU-hours.

## Running

`python3 -W ignore scripts/e89b_parts_of_the_gain.py tok_random`, then `... tok_const`, then `... tok_exact` (each resumes from `data/e89b/<arm>_state`), then without an argument to assemble `references/evidence/e89b_parts_of_the_gain/result.json` (needs E89's `data/e89/tok_like.npy`).
