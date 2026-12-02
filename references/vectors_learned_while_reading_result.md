# E73: the signs' vectors learned while reading (result)

Protocol: [vectors_learned_while_reading_protocol.md](vectors_learned_while_reading_protocol.md), registered before its script, before any arm ran and before E72 was assembled. Evidence: [`evidence/e73_vectors_learned/result.json`](evidence/e73_vectors_learned/result.json) (frozen). Code: [`scripts/e73_vectors_learned.py`](../scripts/e73_vectors_learned.py), the option `field_learn=` of [`ilm/mixer.py`](../ilm/mixer.py), `IlmTheory.Field.field_moves_with_one_vector`. Run 2 December 2026.

**4 of 4 registered predictions held. The vectors learned while reading join the next learner at the baseline's scale: yes.**

## What was run

The first 2²⁶ tokens of MiniMind's token stream, read once, every token predicted before it is learned from, E72's settings; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens).

| Arm | Bits per token | CPU-seconds | Peak GB |
|---|---:|---:|---:|
| E69's `tok_plain`: the learner as in E64 | 4.7565 | 2,393 | 2.29 |
| E72's `tok_field`: the field, fixed vectors | 4.6171 | 3,204 | 4.11 |
| `tok_learn`: the field, vectors learned while reading | 4.4500 | 3,451 | 3.94 |
| E72's `tok_field_bag`: the same with the passage superposed | 4.5921 | 3,648 | 4.00 |
| `tok_learn_bag`: the same with the passage superposed | 4.4439 | 3,836 | 3.99 |

| Difference, token by token [95%] | Bits per token |
|---|---|
| vectors learned against fixed (`tok_learn` − `tok_field`) | -0.167 [-0.168, -0.167] |
| the same with the passage superposed (`tok_learn_bag` − `tok_field_bag`) | -0.148 [-0.149, -0.148] |
| the learned field against the plain learner (`tok_learn` − `tok_plain`) | -0.306 [-0.307, -0.306] |
| with the passage superposed, against the plain learner (`tok_learn_bag` − `tok_plain`) | -0.313 [-0.313, -0.312] |
| learned against fixed, third quarter of the stream | -0.165 [-0.166, -0.165] |
| learned against fixed, last quarter | -0.169 [-0.169, -0.168] |

By blocks of 2²² tokens from token 2²⁵, learned minus fixed: -0.182 | -0.173 | -0.154 | -0.152 | -0.136 | -0.173 | -0.185 | -0.181; with the passage superposed: -0.159 | -0.153 | -0.134 | -0.135 | -0.121 | -0.156 | -0.165 | -0.163.

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | Learned minus fixed at most −0.06 bits per token, the interval excluding zero | -0.167 [-0.168, -0.167]: held |
| 2 | With the passage superposed at most −0.05, the interval excluding zero | -0.148 [-0.149, -0.148]: held |
| 3 | The gain in the last quarter at least 0.8 of that in the third | -0.169 against -0.165: held |
| 4 | Cost: each arm at most 1.5 times its E72 counterpart's CPU-seconds and 4.5 GB | 1.08 and 1.05 times; 3.94 and 3.99 GB: held |

## What this says

* **Learning the vectors while reading nearly doubles what the field gives.** On tokens 2²⁵ to 2²⁶, with tables of 2²² cells, the field whose vectors learn lowers the loss by 0.167 bits per token against the same field with fixed vectors (0.06 was predicted), and by 0.148 with the passage superposed. Against the plain learner the learned field is 0.306 bits per token better (the fixed field 0.139), and with the passage superposed 0.313. The gain does not fade: −0.165 over the third quarter, −0.169 over the last.
* **It held at scale better than anything before it.** Development one doubling earlier (the first 2²⁵ tokens, tables of 2²¹ cells) had shown −0.187 against fixed vectors; the test kept 89% of it. The counted views of E68 and E69 kept a third to a half of their development gains, the fixed field three quarters. A device that learns what resembles what from the text, and uses it for every context near it, does not run out as the tables fill.
* **It costs little.** 1.08 times the CPU-seconds of the fixed field (1.05 with the passage superposed), the same memory (3.9 and 4.0 GB): only the vectors of the last 16 signs take a step after each sign, and their gradient is exact up to that truncation (`IlmTheory.Field.field_moves_with_one_vector`; the step through each scale's normalisation is orthogonal to it, `projected_step_orthogonal`).
* **What it is.** The learner is still one pass, prequential and online: every token is predicted before anything is learned from it. With the vectors learned, the field is a small recurrent model (a linear state with fixed decays, read by learned units at the questions of a code by company) trained by one step a token, beside counts that keep the facts. It is the first part of the learner that generalises over the passage, which is where sections 7f to 7h of the first-principles note located MiniMind's lead.
* **By the registered rule the vectors learned while reading join the next learner at the baseline's scale** (E74, E70's settings with the field, registered after E75, which tests wider vectors).

## Disclosures

* The arms ran beside E72's second arm, E75's arm and development runs of the session, so CPU-seconds were measured under contention.
* The disk of the machine filled at about 06:01 on 2 December while E75's arm saved its state; `tok_learn_bag` had saved its last state at 05:51 and finished at 06:07 without needing another, and its numbers are those of an uninterrupted pass.
* The protocol's text was written into the repository with the arm names of predictions 1 and 2 lost to the shell; they were restored in a second commit minutes later, before the script existed. The thresholds were never changed.
* The signs' vectors have 128 numbers (64 for what stands before a sign, 64 for after), as in E72.
