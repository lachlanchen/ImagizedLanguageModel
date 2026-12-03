# E79e: the plain network's first five minutes at a finer grain (registered addendum; about twenty minutes of the graphics processor)

Registered 3 December 2026, after the first setting of [E66b](training_beside_the_mixer_like_text_protocol.md) was run ([result](e66b_setting_a_result.md)) and before any number of [E79](learner_over_like_text_protocol.md) exists. It changes no file that either registration binds, and none of their predictions, thresholds or decisions.

## Observation

E79's prediction 6 reads: *the plain network of E66b reaches the learner's test loss only after at least fifty times the arithmetic the learner had spent, or not within its registered 7,200 seconds*, and E79's running notes fix that where the network reaches the learner's loss between two of its evaluations, the ratio is reported as the bracket those two evaluations give.

The evaluations of E66b are 300 seconds apart. In setting A the plain network had trained on 74,481,664 tokens at its first evaluation, which is 1.25 × 10¹⁶ operations at the 167,562,240 operations per token of the workstation's [verification](evidence/e66b_like_text/setting_A/verification.json). The learner of E79 spends 331,436 operations on a token, so its whole pass over setting B (339,389,076 tokens) is 1.12 × 10¹⁴ operations and its pass over setting A's 50,000,000 tokens 1.66 × 10¹³. **One step of the registered grid is therefore 111 times the learner's arithmetic in setting B and 753 times in setting A.** If the network is already below the learner's loss at its first evaluation, the registered reading gives "fewer than 111 (753) times" and cannot say on which side of fifty the ratio lies.

Whether that will happen is not known. At 300 seconds the plain network of setting A reads the test tokens at 2.997 bits per character. E79's prediction 2 puts the learner at 3.85 bits per token or less at the end of setting B, which is 2.78 bits per character on its test tokens; if it holds, the network needs more than one step of the grid and the registered grid is enough. If the learner is above about 3.0 bits per character, the crossing falls inside the first interval.

## What is done, and only this

The plain arm of E66b is started again from nothing with the same code (`scripts/gpu/train_beside_like_text.py`, unchanged), data, seed and flags, with two differences: `--eval-minutes 0.25`, and a new output folder. `--hours` stays 2, because the learning rate depends on the trained seconds as a share of the two-hour budget. The run is stopped by hand after the first evaluation at 300 trained seconds or more. Time spent evaluating is not counted as training by the script, as in the registered run. Once for setting B and once for setting A.

```
python3 scripts/gpu/train_beside_like_text.py --mode plain --data runs/e66b_B/data --tokenizer ./tok --eval-minutes 0.25 --out runs/e66b_B/plain_early
python3 scripts/gpu/train_beside_like_text.py --mode plain --data runs/e66b_A/data --tokenizer ./tok --eval-minutes 0.25 --out runs/e66b_A/plain_early
```

Kept: each run's `log.jsonl` (about twenty evaluations) and the per-token probabilities of its evaluations.

## Readings, fixed now

1. **The early run is the registered run's beginning.** At its evaluation nearest 300 trained seconds the early run's test loss is within 0.05 bits per character of the registered plain run's first evaluation in the same setting. (The two differ only in when evaluations interrupt training.) If it is not, the early run is not used for anything and the difference is reported.
2. **The bracket.** The arithmetic at which the network reaches a loss is bracketed by the two consecutive early evaluations around that loss: tokens trained on at each, times 167,562,240. With evaluations fifteen seconds apart a step of the grid is about 5.6 times the learner's arithmetic in setting B and 38 times in setting A.
3. **Prediction 6 of E79** is read with this bracket only where the registered grid gives "before the first evaluation". Its wording and its fifty stand. If the network reaches the learner's loss after 300 seconds, the registered grid decides and this run is reported as a check.
4. **The memory of counted views.** The same early curve of setting A gives where the plain network passes the frozen memory of E66b (4.34 bits per character), with that memory's arithmetic counted by `scripts/operations_per_token.py` for the settings of `scripts/e64_token_join.py`. This is reported in the supplement beside E66b and decides nothing.

No prediction is made of the outcome. This is an instrument for a reading already registered.

## What is not done

No other arm is run at the finer grain. Nothing is fitted or chosen on these evaluations. One seed, as the registered runs.
