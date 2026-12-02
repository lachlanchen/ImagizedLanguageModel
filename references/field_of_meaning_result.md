# E72: a field of meaning images, read by learned units (result)

Protocol: [field_of_meaning_protocol.md](field_of_meaning_protocol.md), registered before its script and before any arm ran. Evidence: [`evidence/e72_field_of_meaning/result.json`](evidence/e72_field_of_meaning/result.json) (frozen). Code: [`scripts/e72_field_of_meaning.py`](../scripts/e72_field_of_meaning.py), the options `field_vectors=`, `field_scales=`, `field_rate=`, `field_gate_depth=` of [`ilm/mixer.py`](../ilm/mixer.py), the theorems of `IlmTheory.Field`. Run 2 December 2026.

**3 of 4 registered predictions held. The field joins the next learner at the baseline's scale: yes.**

## What was run

The first 2²⁶ tokens of MiniMind's token stream, read once, every token predicted before it is learned from, tables of 2²² cells a view; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | Bits per token | CPU-seconds | Peak GB |
|---|---:|---:|---:|
| E69's `tok_plain`: the learner as in E64 | 4.7565 | 2,393 | 2.29 |
| E69's `tok_bag`: with the passage superposed | 4.7024 | 2,775 | 2.38 |
| `tok_field`: with the field and its two readouts | 4.6171 | 3,204 | 4.11 |
| `tok_field_bag`: with the field and the passage superposed | 4.5921 | 3,648 | 4.00 |

| Difference, token by token [95%] | Bits per token |
|---|---|
| the field (`tok_field` − `tok_plain`) | -0.139 [-0.140, -0.139] |
| on top of the passage superposed (`tok_field_bag` − `tok_bag`) | -0.110 [-0.111, -0.110] |
| both against the plain learner (`tok_field_bag` − `tok_plain`) | -0.164 [-0.165, -0.164] |
| the field, third quarter of the stream | -0.136 [-0.137, -0.136] |
| the field, last quarter | -0.143 [-0.143, -0.142] |

By blocks of 2²² tokens from token 2²⁵: the field -0.141 | -0.131 | -0.135 | -0.138 | -0.118 | -0.145 | -0.150 | -0.157; on top of the superposition -0.110 | -0.106 | -0.099 | -0.107 | -0.090 | -0.118 | -0.123 | -0.129.

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | The field at most −0.10 bits per token, the interval excluding zero | -0.139 [-0.140, -0.139]: held |
| 2 | On top of the superposition at most −0.08, the interval excluding zero | -0.110 [-0.111, -0.110]: held |
| 3 | The gain in the last quarter at least 0.8 of that in the third | -0.143 against -0.136: held |
| 4 | Cost: each arm at most twice `tok_plain`'s CPU-seconds and 4 GB | 1.34 and 1.52 times; 4.11 and 4.00 GB: **failed** |

## What this says

* **The first device of this line that generalises, and it holds at scale.** Every sign adds its vector to a field that decays at four time scales, and learned linear units read it at every question. On tokens 2²⁵ to 2²⁶, with tables of 2²² cells, the field lowers the loss by 0.139 bits per token against the plain learner (0.10 was predicted), and the gain does not fade: −0.136 over the third quarter, −0.143 over the last, −0.157 in the final block of 4.2 million tokens. Development on the first 2²⁵ tokens with tables of 2²¹ cells had shown −0.185; the test, one doubling further on, kept three quarters of it. Counted views developed in the same way kept a third to a half (E68, E69): what the units learn about one context serves every context near it in the field, so the gain does not run out as the tables fill.
* **On top of the passage superposed by counts**, it adds 0.110 bits per token; both together are 0.164 below the plain learner, against 0.139 and 0.054 alone: they overlap by about a sixth.
* **Cost.** 1.34 times the plain learner's CPU-seconds, and with the passage superposed 1.31 times the learner with it alone (1.52 times the plain learner), within the registered bound of twice. The peak memory of `tok_field` was 4.105 GB, over the registered 4.0 GB, so prediction 4 failed: the readouts hold 400 million weights in single precision (1.6 GB), one shared and one for each of 121 kinds of last sign at every one of the code's 6,399 questions, each reading the four scales of a 128-number vector; the prediction had been set as if the vectors had 64 numbers.
* **By the registered rule the field joins the settings of the next learner at the baseline's scale** (E70's settings with the field, over all 298.8 million tokens), to be registered with its slice and its join with MiniMind. The vectors learned while reading (E73) were registered before this result was seen and run beside it.

## Disclosures

* The first run of `tok_field` was lost to a restart of the machine at about 02:00 on 2 December, at 50 million tokens, before the script saved anything; the script was given checkpoints (every 2²⁴ tokens; a pass resumed from a checkpoint gives the same numbers) and the arm was run again from the start. No number of it had been seen.
* The arms ran beside E70 (and `tok_field_bag` beside development runs of the session), so CPU-seconds were measured under contention.
* While they ran, the library gained the option `field_learn=` (off here; checked bit-identical with it off).
* The protocol describes the signs' vectors as 64 numbers. `neighbour_vectors`, the function the protocol and the development runs used, gives 128: 64 for what stands before a sign and 64 for what stands after. The runs are as registered; the description was wrong. The kinds of last sign at depth 7 of the code are 121 (the protocol says about 128).
* The 95% intervals are over blocks of 512 consecutive tokens, as registered; neighbouring blocks are not independent, so they are narrower than an interval over passages would be. The difference is large against any such correction (the smallest of the eight block means is −0.118).
