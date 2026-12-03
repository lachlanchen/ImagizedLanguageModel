# E78: a vector for each sign at each time scale, and the field cleared at passage ends (result)

Protocol: [scale_vectors_protocol.md](scale_vectors_protocol.md), registered before its script and before its arms ran. Evidence: [`evidence/e78_scale_vectors/result.json`](evidence/e78_scale_vectors/result.json) (frozen). Code: [`scripts/e78_scale_vectors.py`](../scripts/e78_scale_vectors.py), the options `field_scale_vectors=` and `field_reset=` of [`ilm/mixer.py`](../ilm/mixer.py). Run 2 to 3 December 2026.

**4 of 4 registered predictions held. A vector for each sign at each time scale joins the next learner at the baseline's scale: yes. The field cleared at passage ends: yes.**

## What was run

The first 2²⁶ tokens of MiniMind's token stream, read once, every token predicted before it is learned from; E77's `tok_pairs` with one change in the first arm and a second in the other; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens). In every arm the field is 256 numbers a side over four time scales; in E77's arm a sign adds the same 64 numbers to each of the four, here it adds 64 numbers of its own to each (`IlmTheory.Field.shared_vector_same_division`, `scale_vectors_divide_freely`), so the field has the same size and a sign four times the parameters.

| Arm | Bits per token | CPU-seconds | Peak GB |
|---|---:|---:|---:|
| E69's `tok_plain`: the learner as in E64 | 4.7565 | 2,393 | 2.29 |
| E76's `tok_gain`: vectors learned, 256 a side, each sign's gains | 4.3814 | 8,117 | 2.46 |
| E77's `tok_pairs`: with a vector for every pair of neighbouring signs | 4.2618 | 7,708 | 3.52 |
| `tok_svec`: a vector for each sign at each time scale | 4.2351 | 8,108 | 3.63 |
| `tok_svec_reset`: the same, the field cleared at passage ends | 4.1962 | 8,022 | 3.63 |

| Difference, token by token [95%] | Bits per token |
|---|---|
| a vector a scale against one vector a sign (`tok_svec` − `tok_pairs`) | -0.027 [-0.027, -0.026] |
| third quarter | -0.026 [-0.027, -0.026] |
| last quarter | -0.027 [-0.027, -0.027] |
| cleared at passage ends, on top (`tok_svec_reset` − `tok_svec`) | -0.039 [-0.039, -0.039] |
| both against `tok_pairs` | -0.066 [-0.066, -0.065] |
| a vector a scale against E76's `tok_gain` | -0.146 [-0.147, -0.146] |
| both against the plain learner | -0.560 [-0.561, -0.559] |

By blocks of 2²² tokens from token 2²⁵, against `tok_pairs`: `tok_svec` -0.029 | -0.028 | -0.023 | -0.026 | -0.023 | -0.028 | -0.030 | -0.028; `tok_svec_reset` -0.071 | -0.070 | -0.055 | -0.064 | -0.064 | -0.069 | -0.075 | -0.058.

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | A vector a scale helps: at most −0.02 bits per token, the interval excluding zero | -0.0267 [-0.0269, -0.0265]: held |
| 2 | The gain does not fade: the last quarter at least 0.8 of the third | -0.0271 against -0.0263 (1.03 times): held |
| 3 | Clearing the field helps on top: at most −0.008, the interval excluding zero | -0.0389 [-0.0392, -0.0387]: held |
| 4 | Cost: each arm at most 1.15 times `tok_pairs`' CPU-seconds and at most 0.4 GB more | 1.05 and 1.04 times; 0.11 GB more each: held |

## What this says

* **What a sign says soon and what it says for long are different things, and letting them differ pays.** A sign that adds the same numbers to a fast and a slow integrator must say the same of the next few signs and of the passage. With a vector of its own at each scale it need not, and the loss falls by 0.027 bits per token, evenly through the stream (every block between −0.023 and −0.030). The field is no larger and the cost is 5% more processor time and 0.11 GB.
* **A passage's field should start empty.** Clearing the field at the end of a passage gives a further 0.039 bits per token, nearly five times the registered bar. In MiniMind's file a passage is a short exchange and the next one is about something else; what the slow integrators carry across the boundary is noise. This is larger at scale than in development (−0.022 at a quarter of the text): the better the vectors are learned, the more a stale field costs.
* **Both together:** 0.066 bits per token below E77's arm, for no more memory to speak of.
* **Where the field now stands.** The learned field with pairs, a vector a scale and clearing is 0.560 bits per token below the plain learner of E64's settings on the same tokens (E77: 0.495; E76: 0.375; E72's fixed field: 0.139). From E72 to here every registered step held its decision.
* By the registered rules both options join the next learner at the baseline's scale. With E77 this fixes the recipe of [E79](learner_over_like_text_protocol.md): E74's learner with the field read through each sign's gains at 256 numbers a side, pairs of signs, a vector for each sign at each time scale, and the field cleared at passage ends.

## Disclosures

* The machine restarted four times while the arms ran (21:27, 22:33, 23:07 and about 23:59 UTC on 2 December). Each arm resumed from its last saved state and re-read the stretch since it. Its CPU-seconds are those saved with each state, so a re-read stretch is counted once.
* After the third restart the script was changed, while the arms were stopped, to write a state under a new name and rename it and to save every 2²² tokens instead of every 2²⁴ (commit 2d20c5c1). Nothing that the learner computes was changed. Codex hardened the saving further on `main` (commit 9aca3d3f, merged here at 00:45 UTC on 3 December, during the last stretch); the arms finished on the code they had loaded at 23:59, and the assembly ran on the merged script, which differs only in how a state is saved.
* The two arms ran beside each other and beside E77's arm, so all three were measured under the same contention.
* "Passage end" is the end of a line of MiniMind's file. Whether clearing helps on text whose passages follow one another by topic (an encyclopedia, a book) is not measured here.
