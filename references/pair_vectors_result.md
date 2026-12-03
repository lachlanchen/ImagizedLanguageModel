# E77: pairs of signs with meaning images of their own (result)

Protocol: [pair_vectors_protocol.md](pair_vectors_protocol.md), registered before its script and before its arm ran. Evidence: [`evidence/e77_pair_vectors/result.json`](evidence/e77_pair_vectors/result.json) (frozen). Code: [`scripts/e77_pair_vectors.py`](../scripts/e77_pair_vectors.py), the option `field_pairs=` of [`ilm/mixer.py`](../ilm/mixer.py). Run 2 to 3 December 2026.

**3 of 3 registered predictions held. Pairs of signs with vectors of their own join the next learner at the baseline's scale: yes.**

## What was run

The first 2²⁶ tokens of MiniMind's token stream, read once, every token predicted before it is learned from; E76's `tok_gain` with one change: every pair of neighbouring signs adds a learned vector of its own to the field (a hashed table of 2¹⁸ vectors, 256 numbers a side, starting at zero); measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | Bits per token | CPU-seconds | Peak GB |
|---|---:|---:|---:|
| E69's `tok_plain`: the learner as in E64 | 4.7565 | 2,393 | 2.29 |
| E75's `tok_wide`: vectors learned, 128 a side, units by kind | 4.4099 | 4,890 | 5.61 |
| E76's `tok_gain`: vectors learned, 256 a side, each sign's gains | 4.3814 | 8,117 | 2.46 |
| `tok_pairs`: the same with a vector for every pair of neighbouring signs | 4.2618 | 7,708 | 3.52 |

| Difference, token by token [95%] | Bits per token |
|---|---|
| pairs against no pairs (`tok_pairs` − `tok_gain`) | -0.120 [-0.120, -0.119] |
| third quarter | -0.113 [-0.113, -0.112] |
| last quarter | -0.126 [-0.127, -0.126] |
| against units by kind, 128 a side (`tok_wide`) | -0.148 [-0.149, -0.148] |
| against the plain learner | -0.495 [-0.496, -0.494] |

By blocks of 2²² tokens from token 2²⁵, `tok_pairs` minus `tok_gain`: -0.119 | -0.118 | -0.103 | -0.112 | -0.096 | -0.131 | -0.143 | -0.135.

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | Pairs help: at most −0.04 bits per token, the interval excluding zero | -0.1196 [-0.1200, -0.1193]: held |
| 2 | The gain does not fade: the last quarter at least 0.8 of the third | -0.1264 against -0.1129 (1.12 times): held |
| 3 | Cost: at most 1.2 times `tok_gain`'s CPU-seconds, at most 1.5 GB more at its peak | 0.95 times, 1.06 GB more: held |

## What this says

* **A second layer of signs in the field pays three times what was asked.** The registered bar was −0.04 bits per token, a quarter of what development had shown at a quarter of the text, of the tables and of the width; the measured gain is −0.120, 84% of development's −0.142. It is the largest single step since the vectors were first learned while reading (E73: −0.167).
* **It does not fade.** −0.113 over the third quarter of the stream and −0.126 over the last; the three last blocks are the three largest.
* **It costs memory and no time.** The pair table is 2¹⁸ vectors of 512 numbers: 1.06 GB more at the peak. The CPU-seconds are no more than the control's (7,708 against 8,117; both measured on a shared machine, so the two are equal within what contention moves).
* **Why it helps.** MiniMind's signs are pieces of words, and a Chinese word is often two of them. A field that adds one vector a sign can only add the meanings of the pieces; a vector for the pair is the meaning of the word where the word is not the sum of its pieces. This is the owner's picture of a meaning image at every layer of signs, measured at the layer above the token.
* **Where the field now stands.** With pairs the learned field is 0.495 bits per token below the plain learner of E64's settings on the same tokens (E76: 0.375; E72's fixed field: 0.139).
* By the registered rule pairs of signs join the next learner at the baseline's scale. E78 is measured on top of this arm, and [E79](learner_over_like_text_protocol.md) takes `field_pairs=18` by its own rule.

## Disclosures

* The machine restarted four times while the arm ran (21:27, 22:33, 23:07 and about 23:59 UTC on 2 December). The arm resumed each time from its last saved state and re-read the stretch since it; the log shows the re-read stretches giving the same bits to four decimals. Its CPU-seconds are those saved with each state, so a re-read stretch is counted once.
* After the third restart the script was changed, while the arm was stopped, to write its state under a new name and rename it (so that a restart during the writing cannot leave half a state) and to save every 2²² tokens instead of every 2²⁴ (commit 2d20c5c1). Nothing that the learner computes was changed. Codex hardened the saving further on `main` (commit 9aca3d3f, merged here at 00:45 UTC on 3 December, during the last stretch); the arm finished on the code it had loaded at 23:59, and the assembly ran on the merged script, which differs only in how a state is saved.
* The arm ran beside E78's two arms and the session's development runs, so its CPU-seconds were measured under contention; the control `tok_gain` ran beside E74.
* The table of pairs is hashed; two pairs can share a vector. Its size (2¹⁸) is the one development used and was not varied here.
