# E12c result: reading two characters per step

Protocol: [ilm_first_principles_protocol.md](ilm_first_principles_protocol.md) (section E12c), registered before the code. Evidence: `references/evidence/e12_zh/chunk.json`. Script: `scripts/train_zh_chunk.py`. The run was queued behind other tests.

**The reading holds, with room to spare. A reader that takes two characters per position, so that its body sees half as many positions per character, scores 8.786 bits per character against 8.985 for the one-character reader G on the same targets: 0.200 bits better (0.147 to 0.236), where the registered reading asked only that it stay within 0.2 bits.**

| Times the target was seen in training | Two characters per position | G | Difference |
|---|---|---|---|
| never | 16.35 | 14.73 | +1.62 (-1.02 to +2.15) |
| 1 to 9 | 18.29 | 18.08 | +0.21 (-0.55 to +0.83) |
| 10 to 99 | 18.44 | 17.71 | +0.74 (+0.30 to +1.19) |
| 100 to 999 | 16.29 | 15.98 | +0.31 (+0.20 to +0.39) |
| 1,000 or more | 7.76 | 8.03 | -0.28 (-0.31 to -0.23) |
| **All** (262,080 targets) | **8.786** | 8.985 | **-0.200** |

* 1,016,369 parameters, 4,096 updates, 4.9 hours on the CPU shared with other jobs; body positions per character: 0.5.
* The gain is on frequent characters; on characters seen 10 to 999 times the two-character reader is worse, by 0.3 to 0.7 bits.
* Both readers are far from the count system (5.86 bits at the same data): this compares two small neural readers after one pass, and says that the body can read denser visual units at no loss, as `chunk_steps_lower` allows.
