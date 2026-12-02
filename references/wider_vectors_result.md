# E75: wider vectors for the field (result)

Protocol: [wider_vectors_protocol.md](wider_vectors_protocol.md), registered before its script and before its arm ran. Evidence: [`evidence/e75_wider_vectors/result.json`](evidence/e75_wider_vectors/result.json) (frozen). Code: [`scripts/e75_wider_vectors.py`](../scripts/e75_wider_vectors.py). Run 2 December 2026.

**3 of 3 registered predictions held. The field's vectors are 128 numbers a side in the next learner at the baseline's scale: yes.**

## What was run

The first 2²⁶ tokens of MiniMind's token stream, read once, every token predicted before it is learned from, E73's settings with the field's vectors twice as wide; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | Bits per token | CPU-seconds | Peak GB |
|---|---:|---:|---:|
| E69's `tok_plain`: the learner as in E64 | 4.7565 | 2,393 | 2.29 |
| E72's `tok_field`: the field, fixed vectors | 4.6171 | 3,204 | 4.11 |
| E73's `tok_learn`: the field, vectors learned, 64 numbers a side | 4.4500 | 3,451 | 3.94 |
| `tok_wide`: the same, 128 numbers a side | 4.4099 | 4,890 | 5.61 |

| Difference, token by token [95%] | Bits per token |
|---|---|
| wider against E73's (`tok_wide` − `tok_learn`) | -0.040 [-0.040, -0.040] |
| against the field with fixed vectors | -0.207 [-0.208, -0.207] |
| against the plain learner | -0.347 [-0.347, -0.346] |
| wider against E73's, third quarter | -0.038 [-0.038, -0.038] |
| wider against E73's, last quarter | -0.042 [-0.042, -0.042] |

By blocks of 2²² tokens from token 2²⁵, wider minus E73's: -0.041 | -0.041 | -0.033 | -0.037 | -0.031 | -0.043 | -0.048 | -0.046.

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | Wider minus E73's at most −0.02 bits per token, the interval excluding zero | -0.040 [-0.040, -0.040]: held |
| 2 | The gain in the last quarter at least 0.8 of that in the third | -0.042 against -0.038: held |
| 3 | Cost: at most 1.6 times `tok_learn`'s CPU-seconds and 7 GB | 1.42 times, 5.61 GB: held |

## What this says

* **Wider vectors help, and the help grows.** With 128 numbers a side instead of 64, the learned field lowers the loss by a further 0.040 bits per token on tokens 2²⁵ to 2²⁶ (0.02 was predicted), −0.038 over the third quarter and −0.042 over the last, −0.046 to −0.048 in the final blocks. Development one doubling earlier had shown −0.039: the test kept all of it.
* **Where the field now stands.** The wider learned field is 0.347 bits per token below the plain learner and 0.207 below the field with fixed vectors of E72. Of what the field gives, two fifths came from the field itself, about half from learning its vectors and an eighth from their width.
* **Cost.** 1.42 times the CPU-seconds of E73's arm and 5.6 GB at its peak (the readouts read twice as many numbers, 3.2 GB of weights in single precision), within the registered bounds.
* **The size of the vectors matters in both directions** (32 a side was worse in development), while how far back the vectors' credit goes and a fifth, slower time scale hardly matter: the field's capacity to tell contexts apart is its width. By the registered rule the field's vectors are 128 numbers a side in the next learner at the baseline's scale (E74).
* On characters, in development, starting the vectors from each character's glyph picture instead of its company was worse, and adding the picture beside the company was no better than company of the same width: the width that helps here is width of what is learned, not the picture of the sign.

## Disclosures

* The arm was run three times. The first run stopped at 06:01 on 2 December when the machine's disk filled while it saved its first state (at 2²⁴ tokens), and its partial state could not be used; the second was lost at 12.6 million tokens to a restart of the machine at about 06:20, before its first saved state. Each was run again from the start; the pass is deterministic, and the block means the first two runs printed (all within the first 2²⁴ tokens, before the measured half) are the same as the third's to the last digit (5.6788, 5.1003, 4.9447, 4.8395). The logs are kept in `data/e75/`.
* The arm ran beside development runs of the session, so CPU-seconds were measured under contention.
* While it ran, the library gained the option `field_reset=` (off here; checked bit-identical with it off).
