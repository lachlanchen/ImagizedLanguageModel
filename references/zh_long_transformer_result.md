# E11b: how much compute a transformer needs to match the count memory (result)

Protocol: [zh_long_transformer_protocol.md](zh_long_transformer_protocol.md), registered before the code, with its addendum (checkpoints; a second accounting in CPU-seconds). Evidence: [`evidence/e11b_zh/T_long.json`](evidence/e11b_zh/T_long.json) (frozen), [`evidence/frontier.json`](evidence/frontier.json). Code: [`scripts/train_zh_long.py`](../scripts/train_zh_long.py), [`scripts/summarize_frontier.py`](../scripts/summarize_frontier.py). The run ended on 1 December 2026 after 4 resumes from its per-pass checkpoints (machine restarts).

**In ten passes the transformer did not reach the count memory. Both registered levels are unreached, so by the protocol the multiplier is reported as more than 950 times, and nothing larger, in the registered wall-clock accounting. In CPU-seconds, the second accounting, the transformer has spent 121,392 against 13.8 for the count memory.**

## The curve

Same model, data and test set as E4's table transformer T (width 128, 4 layers, windows of 64 characters, 2²³ training characters of Chinese Wikipedia, 262,144 test characters), ten passes with warm-up and cosine decay.

| Passes | Updates | Seconds at T's measured rate | Training CPU-seconds, cumulative | Test bits per character |
|---:|---:|---:|---:|---:|
| 1 | 4,096 | 1,141 | 4,884 | 7.682 |
| 2 | 8,192 | 2,281 | 9,055 | 6.885 |
| 3 | 12,288 | 3,422 | 22,893 | 6.588 |
| 4 | 16,384 | 4,563 | 40,041 | 6.411 |
| 5 | 20,480 | 5,704 | 54,537 | 6.302 |
| 6 | 24,576 | 6,844 | 65,483 | 6.212 |
| 7 | 28,672 | 7,985 | 78,506 | 6.156 |
| 8 | 32,768 | 9,126 | 93,163 | 6.110 |
| 9 | 36,864 | 10,266 | 107,017 | 6.089 |
| 10 | 40,960 | 11,407 | 121,392 | 6.088 |

## The registered endpoints

| | Level | Reached at | Reported |
|---|---:|---|---|
| 1 | 6.078 (the 4-gram Kneser–Ney memory alone, 12.0 s) | not within ten passes (final 6.088) | multiplier > 950× |
| 2 | 5.988 (the best counts-plus-T mixture) | not within ten passes | multiplier > 950× |

## The second accounting, in CPU-seconds

The transformer's ten passes took 121,392 CPU-seconds of training (all threads, evaluation excluded). The cost of each count system in the same unit is from E14 and E15.

| System | Test bits per character | CPU-seconds | Transformer's CPU-seconds over the system's |
|---|---:|---:|---|
| 4-gram Kneser-Ney counts | 6.078 | 13.8 | > 8765× |
| counts + cache + induction (E14) | 5.860 | 76.8 | > 1581× |
| E14 + table tilt (E15), 256 updates | 5.873 | 1,335.2 | > 91× |
| E14 + table tilt (E15), 512 updates | 5.868 | 2,575.7 | > 47× |
| E14 + table tilt (E15), 1024 updates | 5.860 | 3,681.1 | > 33× |
| E14 + pixel tilt (E15), 256 updates | 5.860 | 1,590.2 | > 76× |
| E14 + pixel tilt (E15), 512 updates | 5.859 | 2,917.8 | > 42× |
| E14 + pixel tilt (E15), 1024 updates | 5.859 | 6,716.0 | > 18× |

All are lower bounds: the transformer ended above every one of these levels.

## What this does and does not say

* A two-million-parameter transformer given ten scheduled passes over 8.4 million characters ends 0.010 bits above a count memory that is built in seconds from the same characters, and 0.228 above the count system with its page memories.
* The schedule decayed to zero, and the last pass moved the loss by 0.001. A longer run with a new schedule, or a larger network, would cross these levels. The numbers are bounds for this network and this schedule.
* The storage runs the other way: 307 MB of counts against 8.3 MB of weights (37 times).
* This is the start of learning, on one processor. At the scale of a released network the picture is different: MiniMind, trained on fifty times more text on a graphics card, is far ahead of everything counted here on its own text ([E64](view_mixer_result.md), [E65](view_mixer_at_scale_protocol.md)).
