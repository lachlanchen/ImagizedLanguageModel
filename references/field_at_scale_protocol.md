# E74: the learned field over the baseline's whole text (registered protocol)

Registered 2 December 2026, after the results of E72, E73 and E75 and before the test script was written or run.

## Observation

E70, the best counting learner, reads the held-back slice of MiniMind's text at 2.989 bits per character against 2.335 for MiniMind. The counted gains add but are small; what is left is generalisation over the passage (sections 7f to 7h of the first-principles note). The field of meaning images is the first device of this line that generalises, and it held at the scale of its tests: on tokens 2²⁵ to 2²⁶ with tables of 2²² cells, the field lowers the loss by 0.139 bits per token against the plain learner ([E72](field_of_meaning_result.md)), learning its vectors while reading lowers it by a further 0.167 ([E73](vectors_learned_while_reading_result.md); the learned field is 0.306 below the plain learner, 0.259 below the learner with the passage superposed), and vectors of 128 numbers a side lower it by a further 0.040 bits per token against 64 ([E75](wider_vectors_result.md), adopted by its rule). The gap to the network is measured on the slice, after all 298.8 million tokens.

## The change

E70's learner (compact cells with admission and E68's layout; the passage superposed, `bag=16`; views of the passage's opening; E64's settings for Chinese), with the learned field as registered: the signs' company vectors (256 numbers, 128 for what stands before a sign and 128 for what stands after, from the first 6.5 million tokens) superposed at four time scales (0.5, 0.9, 0.98, 0.995), read at every question by a shared linear unit and one for each of the 121 kinds of last sign (step 0.1), the vectors of the last 16 signs learned while reading (step 0.01). Nothing else changes.

## Run

The same 298,838,002 tokens of MiniMind's pretraining text as E65 and E70, read once in file order, every token predicted before it is learned from; then the slice in place (the 262,145 characters, 184,243 tokens, that follow the training stream). Saved state every 2²⁵ tokens; a pass resumed from a saved state gives the same numbers as one never stopped.

## Measures (as in E70)

1. Bits per token on the final stretch (the last 2²⁵ tokens before the development text), against E70, token by token, with a 95% interval over blocks of 512 tokens.
2. Bits per character on the slice, against E70 and MiniMind.
3. Joined with MiniMind token by token, the learner's share chosen from the same grid on the same development text as E65 and E70: bits per character and the gain over MiniMind, with an interval.
4. CPU-seconds on one core, and peak memory.

## Predictions

The learned field with the passage superposed was 0.259 bits per token below the learner with the passage superposed at 2²⁶ tokens; from development to test the learned field kept 82% of its gain per doubling. Two more doublings of text and tables give about 0.17 on the stretch, and with the wider vectors of E75 (a further 0.040 at 2²⁶ tokens) about 0.20; the predictions ask for half of that.

1. **The stretch:** E74 minus E70 is at most −0.10 bits per token, the interval excluding zero.
2. **The slice:** at most 2.92 bits per character (E70: 2.989).
3. **Joined with MiniMind:** at least 0.175 bits per character below MiniMind (E70: 0.167).
4. **Not yet the baseline:** still at least 0.25 bits per character above MiniMind (2.585 or above).
5. **Cost:** at most 2.0 times E70's CPU-seconds and 11 GB at its peak.

## Decision

If 1 and 2 hold, the learned field becomes part of the library's settings for a large Chinese text, and E74's final state is the project's Chinese token model (its writing is shown beside E70's). If 1 fails, the field's gain at 2²⁶ tokens did not survive the baseline's scale, and the next step is to find out why before any other full pass.

## What is not done

No setting is changed after any number of this test is seen. The development runs of the field read only the first 2²⁵ tokens, the registered tests the first 2²⁶; the slice and the final stretch are as fresh to the field as they were to E70 (the slice is not fresh in general: E64, E65, E67 and E70 read it, and MiniMind was trained on it).

## Running

`python3 -W ignore scripts/e74_field_at_scale.py run` (resumes from `data/e74/state`), then without an argument to assemble `references/evidence/e74_field_at_scale/result.json`. Run by `data/e74_chain.sh`, which first removes E70's final state (after its writing) for the disk.
