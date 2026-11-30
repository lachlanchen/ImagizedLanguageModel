# E12c result: does training on several faces make the pixel reader independent of the face?

Protocol: [ilm_multiform_protocol.md](ilm_multiform_protocol.md), registered before the code. Evidence: `references/evidence/e12_zh/multiform.json`. Script: `scripts/train_zh_multiform.py`. The run was queued behind other tests and finished after the eye (E39 onward) had answered the question another way.

**Invariance learned: no. The pixel lexicon trained on several faces (GM) loses 2.71 bits per character when the test page is set in an unseen serif face (2.51 to 2.91); the registered bar was 0.5. Training on one face (G) lost 4.83, so several faces halve the gap and do not close it. On the face it was trained on, GM is 0.65 bits worse than G (0.62 to 0.68).**

| Model | Training face | Unseen serif face | Gap |
|---|---|---|---|
| G (one face) | 8.99 | 13.82 | 4.83 |
| GM (several faces) | 9.64 | 12.35 | 2.71 |

Bits per character, 262,144 test targets. Training: 8.3 hours on the CPU.

* On the training face GM is better than G on characters seen fewer than a thousand times and worse on the frequent ones, which carry the average.
* Eight hours of training on several faces leaves a gap of 2.7 bits. The eye of [E39](reading_eye_result.md) has no trained weight, and with the page deciding ([E49](page_decides_result.md)) the reader reads unseen faces at over 99% of their characters. A description that does not change with the face did what more faces in training did not.
