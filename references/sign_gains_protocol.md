# E76: the field read through each sign's gains, its memory spent on width (registered protocol)

Registered 2 December 2026, before the test script was written and before its arm was run. E72, E73 and E75 were known; E74 (the learned field over all of MiniMind's text) was running.

## Observation

The learned field of E73 and E75 is read at every question of the code by a shared linear unit and by one unit for each of 121 kinds of last sign. The units by kind matter (without them the learned field is 0.22 bits per token worse in development), but they are most of the field's memory: 1.6 GB with vectors of 64 numbers a side, 3.2 GB with 128. At the baseline's scale the learner's tables already take 7.3 GB of the machine's 14.3, so the readouts by kind decide how wide the field can be, and E75 showed that width pays.

## The change

The readouts by kind are replaced by a readout through the last sign's own gains (`field_sign_gain` in `ilm/mixer.py`): a second unit at each question whose weights are multiplied, number by number, by a gain vector of the last sign; both the weights and the gains learn (each from the other's value before the step). This reads the field differently after every one of the 6,400 signs, for one vector a sign instead of one unit a kind and question: 52 MB instead of 3.2 GB at the same width. The memory saved is spent on width: the signs' vectors are 256 numbers a side instead of 128. Everything else is E75's `tok_wide`. With the option off the library is bit-identical to the one that ran E72 to E75 (checked for the plain learner, the passage superposed, the field with readouts by kind and learned vectors, the field cleared at passage ends, compact cells; reading and writing).

## Development

Bits per token on the first 2²⁴ tokens of MiniMind's token stream, tables of 2²⁰ cells, second half (no development run has read beyond token 2²⁵), the learned field (`learn16`) with:

| Readout of the field | 64 numbers a side | 128 a side | 256 a side |
|---|---:|---:|---:|
| shared unit only | 5.3626 | | |
| and units by kind (32 kinds) | 5.2322 | | |
| and units by kind (121 kinds; E73, E75) | 5.1423 | 5.0859 (last eighth 5.0130) | would need 6.4 GB at full scale |
| and each sign's gains (this test) | 5.2060 | 5.1347 | 5.0873 (last eighth 5.0057) |

Readouts' memory at 128 a side for the 6,399 questions of the code: units by kind 3.2 GB, each sign's gains 79 MB (a second unit and the gains). At 256 a side each sign's gains reach the quality of the units by kind at 128 a side (5.0873 against 5.0859, and 5.0057 against 5.0130 over the last eighth) in about a twentieth of the memory, for 1.78 times the CPU-seconds (1,896 against 1,065). Development runs of this test were made beside E74, so their CPU-seconds are under contention.

## Arm

The first 2²⁶ tokens of MiniMind's token stream (`data/e65/tokens.raw`), read once, every token predicted before it is learned from; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | What it is |
|---|---|
| E75's `tok_wide` (frozen) | the learned field, 128 numbers a side, read by units by kind |
| E73's `tok_learn`, E72's `tok_field`, E69's `tok_plain` (frozen) | for reference |
| **`tok_gain`** | the learned field, 256 numbers a side, read through each sign's gains instead of by kind |

## Measure

Bits per token over tokens 2²⁵ to 2²⁶, differences taken token by token, with 95% intervals over blocks of 512 tokens; CPU-seconds and peak memory.

## Predictions

1. **No worse:** `tok_gain` minus `tok_wide` is at most +0.01 bits per token (mean over tokens 2²⁵ to 2²⁶).
2. **Not falling behind:** its difference over the last quarter (tokens 3·2²⁴ to 2²⁶) is no larger than over the third quarter.
3. **Memory:** `tok_gain` peaks at 3.0 GB or less (`tok_wide`: 5.6 GB).
4. **Cost:** at most twice `tok_wide`'s CPU-seconds.

## Decision

If 1 and 3 hold, the next learner at the baseline's scale reads the field through each sign's gains with vectors of 256 numbers a side instead of by kind of last sign, and the memory saved stays free for the counts. If 1 fails, the units by kind stay, and width at the baseline's scale is bounded by their memory.

## What is not done

No setting is changed after any number of this test is seen. Readouts by kind and gains together, and widths beyond 256 a side, are other tests.

## Running

`python3 -W ignore scripts/e76_sign_gains.py tok_gain` (resumes from `data/e76/tok_gain_state` after a restart), then without an argument to assemble `references/evidence/e76_sign_gains/result.json`.
