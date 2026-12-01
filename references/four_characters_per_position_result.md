# E63 result: four characters per position

Protocol: [four_characters_per_position_protocol.md](four_characters_per_position_protocol.md), registered before the code. Evidence: `references/evidence/e12_zh/chunk4.json`, weights in `models/e4_zh/C4`. Script: `scripts/train_zh_chunk4.py`. Run 1 December 2026, without interruption (0 resumes).

**Quality is nearly kept at a quarter of the body positions. A reader that takes four characters per position scores 9.033 bits per character, against 8.985 for the one-character reader G on the same targets (+0.048, +0.016 to +0.094; the registered bound was +0.3) and 8.786 for the two-character reader (+0.248, +0.215 to +0.281). Two of three predictions held. The one that failed is the cost per update, measured on a machine that was far busier than when the two-character reader ran.**

| Times the target was seen in training | Targets | Four per position | Two per position | G (one) | Four minus G | Four minus two |
|---|---:|---:|---:|---:|---:|---:|
| never | 264 | 15.11 | 16.35 | 14.73 | +0.38 (-1.51 to +0.83) | -1.24 (-1.54 to +0.02) |
| 1 to 9 | 584 | 18.13 | 18.29 | 18.08 | +0.04 (-1.01 to +0.85) | -0.17 (-0.52 to +0.17) |
| 10 to 99 | 4,150 | 18.35 | 18.44 | 17.71 | +0.64 (+0.13 to +1.14) | -0.10 (-0.30 to +0.05) |
| 100 to 999 | 25,453 | 16.33 | 16.29 | 15.98 | +0.35 (+0.26 to +0.45) | +0.04 (-0.08 to +0.20) |
| 1,000 or more | 231,629 | 8.03 | 7.76 | 8.03 | +0.00 (-0.03 to +0.05) | +0.28 (+0.25 to +0.31) |
| **All** | 262,080 | **9.033** | 8.786 | 8.985 | **+0.048** | +0.248 |

By place in the patch of four, bits per character: 8.914, 9.015, 9.072, 9.132. Only the first is predicted by the body directly; each later one is spelled by the small local part from the body's state and the images of those already spelled, and costs a little more.

| | Prediction | Outcome |
|---|---|---|
| 1 | At most 0.3 bits per character above G, with a quarter of the body positions | +0.048: held |
| 2 | Worse than the two-character reader | +0.248: held |
| 3 | Fewer seconds per update than the two-character reader's 4.34 | 5.34: **failed** |

**Registered decision: a four-character visual unit costs a quarter of the body positions at nearly matched quality.**

What this does and does not say:

* 1,178,673 parameters, 4,096 updates, 6.1 hours of wall time (7.6 CPU-hours) on a four-core machine that was running four to six other jobs for most of the run. The seconds per update are therefore not a measure of the model's cost. The body does a quarter of the work per character by construction (16 positions for 64 characters); whether that shows as time depends on how much of an update is the body, and in a network this small the reader of the patches and the spelling part are a large share. The saving from larger units is capped by the cost of the part that spells them (`larger_units_save_only_the_body`).
* Going from one character per position to two improved the reader (E12c: by 0.200); going from two to four costs 0.248. The best unit for this network on this text is two characters, about a word. Four still reads within 0.05 of one.
* The loss against two characters is on frequent characters (+0.28); on characters seen fewer than 100 times in training the four-character reader is no worse than the two-character one.
* All three readers are small networks after one pass, far from the count system (5.86 bits per character on the same text) and the view mixer. The test compares units of reading; it does not compare a network with counting.
