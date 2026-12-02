# E76: the field read through each sign's gains, its memory spent on width (result)

Protocol: [sign_gains_protocol.md](sign_gains_protocol.md), registered before its script and before its arm ran. Evidence: [`evidence/e76_sign_gains/result.json`](evidence/e76_sign_gains/result.json) (frozen). Code: [`scripts/e76_sign_gains.py`](../scripts/e76_sign_gains.py), the option `field_sign_gain=` of [`ilm/mixer.py`](../ilm/mixer.py). Run 2 December 2026.

**4 of 4 registered predictions held. The next learner at the baseline's scale reads the field through each sign's gains: yes.**

## What was run

The first 2²⁶ tokens of MiniMind's token stream, read once, every token predicted before it is learned from; E75's settings with the units by kind of last sign replaced by a unit read through each sign's gains, and the field's vectors 256 numbers a side instead of 128; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | Bits per token | CPU-seconds | Peak GB |
|---|---:|---:|---:|
| E69's `tok_plain`: the learner as in E64 | 4.7565 | 2,393 | 2.29 |
| E72's `tok_field`: the field, fixed vectors | 4.6171 | 3,204 | 4.11 |
| E73's `tok_learn`: vectors learned, 64 a side, units by kind | 4.4500 | 3,451 | 3.94 |
| E75's `tok_wide`: vectors learned, 128 a side, units by kind | 4.4099 | 4,890 | 5.61 |
| `tok_gain`: vectors learned, 256 a side, each sign's gains | 4.3814 | 8,117 | 2.46 |

| Difference, token by token [95%] | Bits per token |
|---|---|
| each sign's gains, 256 a side, against units by kind, 128 a side (`tok_gain` − `tok_wide`) | -0.029 [-0.029, -0.028] |
| against the plain learner | -0.375 [-0.376, -0.374] |
| third quarter | -0.026 [-0.027, -0.026] |
| last quarter | -0.031 [-0.031, -0.030] |

By blocks of 2²² tokens from token 2²⁵, `tok_gain` minus `tok_wide`: -0.025 | -0.028 | -0.026 | -0.027 | -0.022 | -0.029 | -0.033 | -0.039.

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | No worse: at most +0.01 bits per token | -0.0285: held |
| 2 | Not falling behind: the last quarter's difference no larger than the third's | -0.0307 against -0.0263: held |
| 3 | Memory: peak at most 3.0 GB | 2.46 GB: held |
| 4 | Cost: at most twice `tok_wide`'s CPU-seconds | 1.66 times: held |

## What this says

* **Cheaper and better.** Reading the field through each sign's gains, with the memory saved spent on width (256 numbers a side), is not merely no worse than the units by kind at 128 a side: it is 0.029 bits per token better on tokens 2²⁵ to 2²⁶ (+0.01 was allowed), and the lead grows through the stream (−0.026 over the third quarter, −0.031 over the last, −0.039 in the final block). Development at the smaller scale had shown a tie (−0.001); the gains are many more parameters a sign than the units by kind give it, and they pay as the text grows.
* **In less than half the memory.** 2.46 GB at its peak against 5.61 GB: the readouts take 79 MB instead of 3.2 GB. At the baseline's scale this is what lets the field be wide beside the learner's tables on this machine.
* **For more processor time.** 1.66 times `tok_wide`'s CPU-seconds (8,117 against 4,890), within the registered bound; the wider vectors cost more arithmetic at every question. Measured beside E74 and development runs.
* **Where the field now stands.** The learned field read through each sign's gains is 0.375 bits per token below the plain learner of E64's settings on the same tokens (E72's fixed field: 0.139).
* By the registered rule the next learner at the baseline's scale reads the field through each sign's gains, with vectors of 256 numbers a side. Pairs of signs on top of this arm are registered as E77.

## Disclosures

* The arm ran beside E74 (the learned field over all of MiniMind's text) and development runs of the session, so its CPU-seconds were measured under contention; `tok_wide` ran beside E73's last arm and development runs.
* While it ran, the library gained the options `field_pairs=` and `field_triples=` (off here; checked bit-identical with them off).
