# E64: many counted views, mixed by units that learn while they read (result)

Protocol: [view_mixer_protocol.md](view_mixer_protocol.md), registered before the test code. Evidence: [`evidence/e64_view_mixer/result.json`](evidence/e64_view_mixer/result.json) (frozen), per-block sums in `blocks.npz`, the correction below in `unknown_characters.json`. Code: [`ilm/mixer.py`](../ilm/mixer.py), [`scripts/e64_view_mixer.py`](../scripts/e64_view_mixer.py). Run 1 December 2026.

**8 of 10 registered predictions held (after two corrections found once the test had run, both described below). By the registered rule the view mixer replaces the count system as this project's cheap learner: no, because the margin registered for Chinese Wikipedia was missed, although it is the better learner on all three texts. A sign's image carries likeness that prediction can use: yes. It does not reach the baseline's quality, as predicted.**

## What was run

A new model reads the training text once and then the test text, each sign predicted before it is learned from. Nothing is fitted beforehand. Bits per character on the test text:

| Text | Test characters | View mixer | Count system | Reference compressor | View mixer, frozen after training | CPU-seconds, whole pass |
|---|---:|---:|---:|---:|---:|---:|
| English | 1,285,622 | **1.529** | 1.769 | 1.567 | 1.865 | 92 |
| Chinese Wikipedia | 262,145 | **5.316** | 5.405 | 5.626 | 6.223 | 282 |
| MiniMind's text | 262,145 | **3.808** | 4.508 | 4.055 | 4.788 | 266 |

The reference is `zpaq` 7.15, method 5: the size of the training text and test text coded together, less the size of the training text alone.

## First correction, found after registration: characters never shown

In the English and MiniMind texts the learner's signs are the characters of the training text, and a test character never met there is one sign for "unknown". The learner's bits for it do not say which character it is, so they are not a complete code. Each such character is charged log₂ 1,114,112 = 20.09 bits here, the cost of naming it among all code points: 58 of the English test characters (+0.0009 bits per character) and 426 of MiniMind's (+0.033). The table above includes the charge; without it the numbers are 1.528 and 3.775. Chinese Wikipedia needs none: every character of its inventory is a sign. The charge is the same for every arm of a text, so differences between arms are unchanged. No prediction about these numbers changes with the charge. ([`scripts/e64_unknown_characters.py`](../scripts/e64_unknown_characters.py))

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | English: at least 0.15 below the count system and below the reference | 1.529 against 1.769 and 1.567: held |
| 2 | Chinese Wikipedia: the same | 5.316 against 5.405 and 5.626: **failed** |
| 3 | MiniMind's text: the same | 3.808 against 4.508 and 4.055: held |
| 4 | The code by company reads at least 0.02 below the code by frequency on both Chinese texts | 0.034 and 0.036: held |
| 5 | A code built from glyph shapes alone reads below the code by frequency (Chinese Wikipedia) | -0.027 [-0.031, -0.022]: held |
| 6 | Without passage and stretch views the learner is at least 0.10 worse on both Chinese texts | 0.187 and 0.193: held |
| 7 | Frozen after the training text it is worse on all three texts | 0.336, 0.907, 0.981: held |
| 8 | Every pass under 15 CPU-minutes | the longest took 294 CPU-seconds: held |
| 9 | Still at least 1.0 bits per character above MiniMind on MiniMind's text | 1.473 above (3.808 against 2.335): held |
| 10 | Joined with MiniMind (share 0.2) at least 0.10 below MiniMind alone on that text | done validly (below): 2.278 against 2.335, -0.057 [-0.063, -0.051]: **failed** |

## What each part is worth

Bits per character lost when one thing is taken away (arm minus the learner as set; 95% intervals by resampling blocks of 512 characters):

| Text | Code by frequency in place of company | No passage or stretch views | No content-sign views | Frozen after training |
|---|---:|---:|---:|---:|
| English | +0.004 [+0.003, +0.005] | +0.011 [+0.010, +0.011] | not applicable | +0.336 [+0.329, +0.344] |
| Chinese Wikipedia | +0.034 [+0.029, +0.039] | +0.187 [+0.174, +0.200] | +0.061 [+0.058, +0.066] | +0.907 [+0.858, +0.962] |
| MiniMind's text | +0.036 [+0.032, +0.040] | +0.193 [+0.182, +0.204] | +0.047 [+0.045, +0.049] | +0.981 [+0.931, +1.034] |

On Chinese Wikipedia the four codes read: by frequency 5.351, by glyph shape alone 5.324, by company 5.316, by company and shape together 5.313. Shape alone recovers 78% of what company gives.

## Against MiniMind, on MiniMind's own text

MiniMind2-Small as released reads the slice at 2.335 bits per character. It was trained on the whole file, the slice included; the learner had read the first 2% of the file and reads the slice at 3.808.

**The join as registered is not a model.** Prediction 10 gave each of MiniMind's tokens the learner's bits for its characters and mixed the two probabilities token by token. MiniMind's tokens are pieces of bytes: one token can be the beginning of another, and a rare character is several tokens (5.2% of the slice's tokens share their characters with the token before). The probability of a token's characters is then larger than the probability that the next token is that token, such numbers sum to more than one over the next tokens, and the learner is credited too much. The registered computation gave 2.174, a gain of 0.161; that number is an upper estimate and is not used.

**The valid join.** The same learner was run with MiniMind's 6,400 tokens as its signs (same views and settings; [`scripts/e64_token_join.py`](../scripts/e64_token_join.py), `evidence/e64_view_mixer/token_level_join.json`). It reads the slice at 3.860 bits per character. Both parts now give every next token a probability that sums to one, so their mixture is a model. With the registered share of 0.2 (also the best of six on development text) the join reads the slice at **2.278**, which is 0.057 below MiniMind alone [0.051, 0.063]. The predicted 0.10 is not reached: prediction 10 fails. The learner is the better of the two on 18% of tokens; taking the better at each token, which no model can do, would give 2.007.

**Where MiniMind is ahead** ([`scripts/e64_where_the_network_is_ahead.py`](../scripts/e64_where_the_network_is_ahead.py), same slice, the token learner against MiniMind, bits per token):

| Tokens | Share of tokens | View mixer | MiniMind |
|---|---:|---:|---:|
| Characters into the passage: 0 to 15 | 13.3% | 5.79 | 4.21 |
| Characters into the passage: 16 to 63 | 20.1% | 5.51 | 3.49 |
| Characters into the passage: 64 to 255 | 43.5% | 5.52 | 3.15 |
| Characters into the passage: 256 and more | 23.1% | 5.25 | 2.99 |
| Whether the token stands earlier in the passage: stands earlier | 43.7% | 3.76 | 2.28 |
| Whether the token stands earlier in the passage: new to the passage | 56.3% | 6.84 | 4.13 |
| How many bits the mixer needed for the token: under 1 | 18.9% | 0.38 | 0.51 |
| How many bits the mixer needed for the token: 1 to 4 | 27.0% | 2.40 | 1.55 |
| How many bits the mixer needed for the token: 4 to 8 | 26.2% | 5.92 | 3.51 |
| How many bits the mixer needed for the token: 8 to 12 | 18.0% | 9.80 | 5.96 |
| How many bits the mixer needed for the token: 12 and more | 9.9% | 14.74 | 8.23 |

MiniMind leads from the first characters of a passage on this slice and its lead grows as the passage goes on: from the first sixteen characters to the stretch beyond 256 it gains 1.22 bits per token and the learner 0.54. Most of the gap is on tokens new to the passage. Where the learner needs under one bit the two are level. In development, on text next to what the learner had read and with characters as its signs, the two were level in the first sixteen characters of a passage (3.81 and 3.63 bits per character) and MiniMind then pulled ahead in the same way (`evidence/minimind_baseline/what_counting_misses.json`; the join and the table by sureness in that file suffer from the fault above and are not used).

## Disclosures

* **The frozen arm is harsher than registered.** The protocol said the frozen model's passage views would still see the test passage. In the code nothing is written when learning is off, so those views do not count either; only the match still sees the test text. The prediction it serves (frozen is worse) does not depend on this.
* **The unknown-character charge** above was not in the protocol, and the valid join replaces the registered one. Both were found after registration and before this document was written.
* **The registered decision.** By the rule as registered the view mixer replaces the count system only if predictions 1 to 3 all hold. It is better than the count system on all three texts and better than the reference on all three; whether the rule is met is stated at the top.
* **Learning while reading is part of the method.** The learner's numbers are for a model that changes as it reads the test text, each sign after it has been predicted. MiniMind and the count system do not change. The frozen column shows the learner without it.
* **The devices are known.** Context mixing, indirect counts and match models come from statistical data compression. What is ours is the signs as units, the code by likeness and by glyph shape, the content-sign and passage views, and the proofs (`formal/ilm_theory/IlmTheory/Mixer.lean`).
* The reference compressor had been run on the English and MiniMind test texts before registration (1.567 and 4.055, as the protocol states); the Chinese Wikipedia reference was first measured in the test.
* The model predicts; nothing here shows that it understands.

## What follows

* [E65](view_mixer_at_scale_protocol.md), registered: the same learner over the whole of MiniMind's pretraining text, the scale at which the baseline was trained.
* [E61](training_beside_memory_protocol.md), registered, needs a graphics card: a network trained beside the learner and asked only for what the learner cannot count.
