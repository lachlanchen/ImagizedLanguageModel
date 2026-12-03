# E85: what a trained network keeps of far context when its order is destroyed (result)

3 December 2026. [Protocol](shuffled_far_context_protocol.md), registered before any code and before the network was given any reordered input. Frozen result: [`result.json`](evidence/e85_shuffled_far_context/result.json), with the bits of every target in every condition (`own_bits.npz`, `wikipedia_bits.npz`). Script: `scripts/e85_shuffled_far_context.py`. The network is MiniMind2-Small as released, forward only; 36 processor-minutes.

## Outcome

Four of six predictions held. The registered decision for pieces is met:

> **A trained network keeps four fifths of what far context is worth to it when everything farther back than sixteen tokens is cut into pieces of eight tokens and the pieces are put in random order.** By the theorem the test rests on (`IlmTheory.Shuffle`), a reader of the *bag* of those pieces therefore exists that loses no more. Order matters inside a piece; of the order among pieces the network needs at most a fifth.

For single tokens the test certifies little: in random order they keep about a quarter, and tokens farther back than sixty-four, shuffled, keep nothing at all. The theorem's bound has one side, so this does not say a bag of tokens holds little; it says this network cannot read one.

## The numbers

Bits per token on the eight targets of each case; 95% intervals over cases (1,000 resamples). A case has at least 80 tokens of its passage before its first target (194 on average in the own text, 213 in Wikipedia).

**The network's own text** (800 cases from 374 passages; the text decides):

| what stands before the targets | bits per token | above the passage in order | share kept of what far context is worth |
|---|---|---|---|
| A: the passage in order | 2.710 | | 1 |
| N16: only the 16 tokens before the first target | 4.259 | 1.549 (1.443 to 1.656) | 0 |
| N64: only the 64 tokens before | 3.224 | 0.514 (0.446 to 0.582) | 0.668 (0.635 to 0.702) |
| **P16: far part in pieces of eight, random order; one order** | 3.161 | 0.451 (0.410 to 0.493) | 0.709 (0.687 to 0.729) |
| **P16, four orders averaged** | 3.005 | 0.295 (0.262 to 0.332) | **0.810 (0.791 to 0.830)** |
| S16: far part token by token in random order; one order | 3.994 | 1.284 (1.204 to 1.368) | 0.171 (0.143 to 0.197) |
| S16, four orders averaged | 3.844 | 1.134 (1.053 to 1.212) | 0.268 (0.241 to 0.295) |
| S64: tokens beyond 64 in random order, the 64 nearest in place | 3.231 | 0.521 (0.465 to 0.584) | 0.664 (0.632 to 0.694) |
| R16 (control): the far part of another passage | 4.720 | 2.010 (1.906 to 2.135) | −0.298 (−0.341 to −0.260) |

On the first target alone: with the sixteen tokens of the near window in random order (X) the loss is 14.84 bits, 11.99 above the passage in order; with the far part in random order it is 1.41 above. The ratio is 8.5 (7.5 to 9.7).

**Held-back Chinese Wikipedia**, which the network never read (400 cases from 173 passages):

| | bits per token | share kept |
|---|---|---|
| A | 5.085 | 1 |
| N16 | 6.109 (1.024 above; 0.928 to 1.125) | 0 |
| N64 | 5.329 | 0.762 (0.719 to 0.804) |
| P16, one order | 5.224 | 0.864 (0.834 to 0.894) |
| **P16, four orders averaged** | 5.130 | **0.956 (0.928 to 0.989)** |
| S16, one order | 5.698 | 0.402 (0.353 to 0.453) |
| S16, four orders averaged | 5.590 | 0.507 (0.455 to 0.555) |
| S64 | 5.272 | 0.818 (0.778 to 0.857) |
| R16 (control) | 5.593 | 0.504 (0.435 to 0.581) |

## Predictions

| | prediction (own text) | outcome |
|---|---|---|
| 1 | far context is worth at least 0.8 bits per token | **held**: 1.549 |
| 2 | a bag of single tokens keeps a third or more (S16, four orders averaged) | **failed**: 0.268 |
| 3 | a bag of pieces of eight keeps two thirds or more, and more than the bag of tokens | **held**: 0.810; pieces below tokens by 0.839 bits (0.780 to 0.901) |
| 4 | beyond sixty-four tokens order is worth at most 0.15 bits | **failed**: S64 is 0.521 above A, level with having no tokens beyond 64 (0.514) |
| 5 | the far part of another passage keeps at most a tenth | **held**, and beyond the prediction: it *costs* 0.46 bits per token |
| 6 | on the first target, shuffling the near window costs at least three times shuffling the far part | **held**: 8.5 times |

On Wikipedia predictions 1, 2, 3 and 6 would hold and 4 and 5 would fail; the own text decides, as registered.

## Decision, by the registered rule

* Prediction 3 holds, so the article states that a trained network keeps at least four fifths of what far context is worth to it when the far context is cut into pieces of eight tokens in random order (0.81 on its own text, 0.96 on text it never read), that by the theorem a reader of a bag of short pieces exists with at most that loss, and that this holds at the grain of tokens. The far part of the next learner is to keep short pieces without their place beside its sums.
* Prediction 2 does not hold with a share of a half, so nothing is stated about a bag of single tokens from this test. That question stays with [E84](far_records_at_token_grain_protocol.md), where networks are trained to read such records.
* The clause for a network that "loses most when order is destroyed" (P16 under a third) does not apply.

## What the two failures say

**Prediction 4.** The network given every token beyond sixty-four in random order reads exactly as well as the network given nothing beyond sixty-four (3.231 against 3.224 on its own text). It is not that those tokens are worth nothing: in order they are worth 0.51 bits a token. Shuffled singly, the network gets none of it. On Wikipedia it gets a little (0.057). The prediction took for granted that a network reads a shuffled bag about as well as a bag can be read; that is what failed, and it is the one-sided case the theorem warns of (`shuffled_loss_can_overstate`).

**Prediction 2** fails for the same reason, less sharply.

**The control.** On the network's own text the far part of another passage is worse than no far part by 0.46 bits per token: the network follows what stands there. On Wikipedia it is *better* than no far part by half of what the true far part is worth: half of what N16 − A measures on that text is not knowledge of this passage (the kind of text, and a context that does not begin in the middle of a line). Measured from the control instead of from N16, the true passage in pieces of eight keeps 91% on Wikipedia ((5.593 − 5.130) / (5.593 − 5.085)) and the true passage shuffled singly keeps 1%: token by token in random order, the true far part is worth no more to this network than another passage's far part in order. The registered shares above are from N16, as the protocol fixes; the protocol registered this limit.

**By depth** (own text): the share kept by pieces of eight is 0.84, 0.80 and 0.74 for first targets 80 to 160, 160 to 320 and 320 to 500 tokens into the passage; by single tokens 0.32, 0.24 and 0.18.

## Development beside the test: the counting learner on the same targets

Not registered; frozen arrays only ([`e85_targets_e74_learner.json`](evidence/learner_against_network_by_target/e85_targets_e74_learner.json), `scripts/dev_learner_on_e85_targets.py`). [E74](field_at_scale_result.md)'s learner read these very tokens in its one pass, and its bits on the 6,400 targets are kept. It reads them at **3.865 bits per token**: between the network given the far tokens shuffled (3.844 with four orders averaged) and the network given only sixteen tokens (4.259), and far from the network given pieces of eight (3.005) or the passage (2.710). Of what far context is worth to the network the learner recovers a quarter.

Split by what the passage holds of each target (within a row every column is scored on the same targets):

| the target token | share of targets | learner | network: passage | 16 tokens | 64 tokens | pieces of eight | tokens shuffled | share of the learner's gap |
|---|---|---|---|---|---|---|---|---|
| does not occur earlier in the passage | 0.404 | 5.11 | 3.84 | 4.60 | 4.00 | 4.09 | 4.45 | 0.44 |
| occurs, never straight after the token before the target | 0.298 | 4.42 | 2.87 | 4.26 | 3.20 | 3.13 | 3.66 | 0.40 |
| occurs straight after that token | 0.114 | 2.57 | 1.61 | 4.10 | 2.52 | 1.78 | 3.34 | 0.10 |
| occurs straight after the two tokens before | 0.183 | 1.02 | 0.64 | 3.61 | 1.99 | 1.16 | 3.12 | 0.06 |

(Pieces and shuffled tokens with four orders averaged.) Three things stand out.

1. **Where the passage holds the pair, the learner is already near the network.** Its counted views of the passage read a target that followed the same token before at 2.57 and 1.02 bits, where the network with sixteen tokens reads 4.10 and 3.61. Those targets are 30% of all and 16% of the gap.
2. **Five sixths of the gap is at targets no earlier pair gives away, and there the learner is behind the network *given sixteen tokens*** (5.11 against 4.60; 4.42 against 4.26). The learner sees the whole passage and all the text before it; the network in that column sees sixteen tokens. So most of the gap is not a matter of the far record at all: it is the reading of a near context that was not met before.
3. **A token that occurred in the passage, anywhere, is worth 1.4 bits to the network (4.26 to 2.87) and little to the learner.** Shuffled singly the passage still gives the network 0.6 bits of it; the learner's sums hold the same information and its reading does not use it as well.

So the far part the registered decision asks for (pieces without their place) addresses the smaller share. The larger is the near reading where counting has no context to count on, the question the first-principles note calls open: which contexts are alike.

## Limits

As registered: forward only, a network never shown reordered text, so every share kept is a lower bound and every rise an upper bound on what order is worth. One network of one size. N16 and N64 start in the middle of a line, which the network never met; the control shows that on Wikipedia this accounts for half of N16 − A. The own text is text the network was trained on. Targets stand 16 to 23 tokens after the reordered part, in passages of 88 tokens or more. The learner in the development table is E74's, not the later recipe of [E78](scale_vectors_result.md), whose bits on these tokens do not exist.
