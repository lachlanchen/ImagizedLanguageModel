# E87: at what grain a past turns from a sequence into a bag (result)

Run on 3 December 2026 as registered in [the protocol](grain_of_order_protocol.md); frozen in [`references/evidence/e87_grain_of_order/`](evidence/e87_grain_of_order/result.json) with the bits of every target in every new condition. Script: [`scripts/e87_grain_of_order.py`](../scripts/e87_grain_of_order.py). It follows [E85](shuffled_far_context_result.md) and uses its network (MiniMind2-Small as released, forward only), its 800 cases of the network's own text and 400 of held-back Chinese Wikipedia, its eight targets a case and its frozen bits. Nothing in E85's result changed.

**All six predictions held. By the registered rule: to this network the far part of a passage is a bag of short runs, and the far record of the next learner is to hold images of runs of four tokens.**

## What was done

The far part of a passage is everything farther back than the sixteen tokens before the first target. It was cut into runs of L tokens counted back from the near window (L = 2, 4, 8, 16, 32) and rearranged in one of two ways, four random orders each:

* **runs whole, their order random** (the order inside a run kept, the order among runs destroyed);
* **runs in place, the order inside them random** (the order among runs kept, the order inside destroyed; no token moves farther than L − 1 places).

Whole runs of eight are E85's "pieces" and were not run again. Before anything new was scored the script scored the passage in order on the first 40 cases of each text and compared with E85's frozen bits: the largest difference was 0.00002 bits a token on the own text and 0.00003 on Wikipedia (0.001 allowed).

The score is E85's: the share kept, (loss with sixteen tokens − loss in the condition) / (loss with sixteen tokens − loss with the passage in order), with the predictions of the four orders averaged in probability, and a 95% interval from 1,000 resamples of cases.

## The network's own text (800 cases; this text decides)

Far context is worth 1.549 bits per token (1.445 to 1.651): 2.710 with the passage in order, 4.259 with sixteen tokens.

| tokens in a run | runs whole, order random | runs in place, shuffled inside | whole less shuffled, bits per token |
|---|---|---|---|
| 1 (single tokens in random order, E85) | 0.268 (0.244–0.295) | 1 (the passage) | |
| 2 | 0.477 (0.452–0.502) | 0.807 (0.790–0.823) | −0.511 |
| 4 | 0.683 (0.663–0.704) | 0.604 (0.584–0.625) | +0.123 (0.089–0.160) |
| 8 | 0.810 (0.791–0.831) | 0.483 (0.461–0.506) | +0.505 |
| 16 | 0.881 (0.862–0.899) | 0.387 (0.362–0.410) | +0.766 |
| 32 | 0.925 (0.910–0.941) | 0.354 (0.329–0.379) | +0.884 |
| the whole far part | 1 (the passage) | 0.268 (single tokens in random order) | |

In a single order every share is lower: whole runs 0.347, 0.566, 0.709, 0.797, 0.851 and shuffled runs 0.684, 0.470, 0.367, 0.284, 0.250 at 2 to 32 tokens (single tokens 0.171). The network reads a rearranged past worse in any one order than a reader averaged over orders does, as the theorem says it may.

Three things can be read from the table.

1. **Short runs carry most of it.** Pairs of neighbouring tokens in random order keep nearly half of what far context is worth, runs of four two thirds, runs of eight four fifths.
2. **The place of a far token is worth little.** With runs of thirty-two shuffled inside, every token is still within thirty-one places of where it stood, and the network keeps 0.354, which is 0.09 more than the bag of single tokens in no order at all (0.268). With runs of sixteen it keeps 0.387.
3. **The crossing is between two and four tokens.** Exchanging far tokens within pairs costs a fifth of what far context is worth (0.807 kept), and is the milder damage at that length. From four tokens on, a run kept whole and moved anywhere is worth more than a run kept in place and stirred.

## Text the network never read (400 cases of held-back Wikipedia)

Far context is worth 1.025 bits per token (0.936 to 1.119) measured from sixteen tokens. E85's control showed that on this text half of that is not knowledge of the passage: the far part of *another* passage already gives 0.50 of it. So the shares are given both ways.

| tokens in a run | whole, from sixteen tokens | shuffled inside, from sixteen tokens | whole, from the control | shuffled inside, from the control |
|---|---|---|---|---|
| 1 (single tokens) | 0.507 | | 0.006 | |
| 2 | 0.714 (0.669–0.763) | 0.886 (0.852–0.919) | 0.423 | 0.770 |
| 4 | 0.870 (0.831–0.910) | 0.743 (0.704–0.787) | 0.738 | 0.482 |
| 8 | 0.956 (0.926–0.985) | 0.649 (0.606–0.693) | 0.912 | 0.291 |
| 16 | 0.997 (0.974–1.023) | 0.586 (0.536–0.635) | 0.995 | 0.166 |
| 32 | 1.009 (0.988–1.028) | 0.550 (0.503–0.600) | 1.019 | 0.092 |

Measured from the control, the picture is the own text's with its contrasts sharpened: the bag of this passage's single tokens tells the network nothing that another passage's tokens do not (0.006), tokens kept within thirty-two places of where they stood a tenth, and whole runs of four in random order three quarters, of eight nine tenths. The curves cross between two and four tokens here as well.

## Predictions

| | prediction (own text, four orders averaged) | outcome |
|---|---|---|
| 1 | longer whole runs keep more | **held**: 0.477 < 0.683 < 0.810 < 0.881 < 0.925 |
| 2 | longer shuffled runs keep less | **held**: 0.807 > 0.604 > 0.483 > 0.387 > 0.354 |
| 3 | whole runs of two keep at least 0.40, of four at least 0.60 | **held**: 0.477 and 0.683 |
| 4 | shuffled runs of eight keep at most 0.50, and at least 0.30 less than whole runs of eight | **held**: 0.483 and 0.327 less (the interval of the first, 0.461 to 0.506, reaches the bar) |
| 5 | the crossing is between two and four tokens | **held**: 0.807 > 0.477 at two, 0.683 > 0.604 at four |
| 6 | whole runs of thirty-two keep at least 0.90 | **held**: 0.925 |

## Decision, by the registered rule

Predictions 3 and 4 hold. The article states that to a trained network the far part of a passage is a bag of short runs: the order inside runs of four to eight tokens carries what it needs of order and the order among them little; the two curves replace E85's bars as a panel of its figure. The far record of the next learner is to hold images of runs of **four** tokens, the shortest length at which whole runs in random order keep 0.6.

## What the shares certify

For any finite group of rearrangements of a past, the reader that averages a given reader over the group cannot see those rearrangements and loses at most the given reader's mean loss over them; a reader blind to a group is blind to its subgroups; and the mean prediction over a few sampled rearrangements is, on average, still an upper bound (`IlmTheory/Orbit.lean`: `exists_blind_reader_within_mean_loss`, `blind_to_subgroup`, `bound_for_larger_group`, `loss_of_averaged_le_mean_sampled_loss`). So:

* a reader of a **bag of runs of four** tokens exists that keeps at least 0.68 of what far context is worth to this network on its own text, of runs of two 0.48, of eight 0.81;
* a reader of a **sequence of bags of thirty-two** tokens exists that keeps at least 0.35.

Each bound has one side. A share kept is a lower bound on what the corresponding record holds; a low share (the 0.27 of single tokens, the 0.35 of stirred runs of thirty-two) shows what this network cannot read, not what the record lacks. Whether a reader *trained* on such a record reads more from it is what [E84](far_records_at_token_grain_protocol.md) and [E86](far_runs_at_token_grain_protocol.md) test on the graphics processor.

## What it means for the learner

The learner's field already has this layer in part. Images for pairs of neighbouring signs added to the field lowered its loss by 0.120 bits per token ([E77](pair_vectors_result.md)), the largest single step after learning the images; in development, images for runs of three added a fifth as much again. E87 says from the network's side why: nearly half of what far context is worth sits in pairs, and two thirds in runs of four. It also says what the field need not keep: a far token's place. A sum has none, and the network makes little use of it.

It does not say that images of longer runs will pay in the learner as they stand. A hashed table of run images is asked to hold many more distinct runs than pairs, and development's fifth is a warning. The registered rule fixes the unit (four tokens); how such images are best formed (from the images of their tokens, as in E86's arms, rather than one image a run) is open.

## Limits

One released network of one size, forward only, never shown rearranged text. Runs are cut at fixed places counted back from the near window, and cut words; tokens are pieces of words, mostly single characters. The own text is text the network was trained on. The targets were scored before, in E85; no setting was fitted to them. Shares are measured from the loss with sixteen tokens, whose input begins in the middle of a line; on Wikipedia half of that worth is not knowledge of the passage, which is why its shares are also given from the control.

## Cost

Thirty-six passes over 1,200 cases: 58 minutes on two threads of this machine's processor (three hours allowed).
