# E71: a small network trained beside the view mixer, on this machine's CPU (result)

3 December 2026. [Protocol](beside_the_mixer_on_cpu_protocol.md), registered 1 December before the arms were run. Frozen result: [`result.json`](evidence/e71_beside_the_mixer_on_cpu/result.json) (written by `scripts/e71_assemble.py`); the conditions the arms ran under and the arms compared by steps: [`conditions.json`](evidence/e71_beside_the_mixer_on_cpu/conditions.json) (`scripts/e71_conditions.py`, written after the arms had started and reading only their logs).

## Outcome

Two of four predictions held and the registered decision is **not met**: at this size a network trained on the loss of the join is not the better partner. The same network trained alone and joined with the same mixer afterwards reads the held-out tokens a little better.

| at the end of two hours of training | bits per character |
|---|---|
| the view mixer alone | 3.864 |
| network trained beside the mixer, read alone | 4.821 |
| network trained alone | 3.912 |
| **network trained beside the mixer, joined with it** | **3.412** |
| **network trained alone, joined with the same mixer afterwards** | **3.395** |

(Held-out: the first 65,536 tokens of the slice; the join's share fitted on the first half and everything scored on the second half, as registered. The network is of width 256 with 4 layers, trained on the first 2²⁴ tokens of MiniMind's stream.)

| prediction | outcome |
|---|---|
| 1. the beside arm's join is at least 0.02 below the plain network joined afterwards | **failed**: it is 0.017 above |
| 2. ahead at every evaluation from the second on, at equal seconds | **failed**: ahead at ten evaluations, behind at the last two; see the conditions below, which make this comparison worthless |
| 3. the beside arm's network, read alone, is worse than the plain network | held: 4.821 against 3.912 |
| 4. the beside arm's join is below the mixer alone | held: 3.412 against 3.864 |

## The registered conditions were not kept

The protocol says: four threads, one arm at a time, nothing else running. Other work of this project ran on the same machine beside both arms (single-thread measurements for other tests, at the lowest priority, one to five at a time; later, for minutes at a time, a proof audit and short checks). Measured on the plain arm in ten-minute intervals, the training makes 1.85 steps a second alone, 0.23 with one single-thread job beside it and 0.1 with five; the scheduler class of the job beside made no difference.

Steps a second in each ten-minute interval of training (an asterisk marks an interval below 1.2):

| arm | intervals in order |
|---|---|
| beside | 1.26, 1.51, 1.42, 1.75, 1.50, 1.44, 1.80, 1.25, 0.86\*, 0.23\*, 0.19\*, 0.18\* |
| plain | 0.10\*, 0.08\*, 0.14\*, 0.17\*, 0.23\*, 1.85, 1.22, 1.79, 1.50, 2.03, 2.05, 2.02 |

The beside arm was slowed in its last 2,400 seconds, the plain arm in its first 3,032. By chance the totals are close: 8,045 steps beside and 7,848 alone. The comparison the protocol registers, at equal seconds, therefore does not compare like with like at any time before the end: prediction 2 shows the beside arm "ahead" for as long as the plain arm had made a fraction of its steps, and is reported as failed without weight.

**At equal steps** (the plain arm's scores interpolated on the logarithm of its steps), the join of the plain network is below the join of the beside arm at every one of the ten evaluations they share:

| steps | beside, joined | alone, joined afterwards | difference |
|---|---|---|---|
| 756 | 3.791 | 3.748 | +0.043 |
| 1,664 | 3.683 | 3.641 | +0.042 |
| 2,519 | 3.620 | 3.561 | +0.059 |
| 3,568 | 3.561 | 3.497 | +0.064 |
| 4,471 | 3.510 | 3.458 | +0.052 |
| 5,334 | 3.479 | 3.437 | +0.042 |
| 6,421 | 3.452 | 3.414 | +0.038 |
| 7,172 | 3.434 | 3.403 | +0.032 |
| 7,688 | 3.417 | 3.397 | +0.020 |
| 7,824 | 3.415 | 3.395 | +0.020 |

This reading has a fault of its own, also not removable: the step size follows the seconds of training (warm-up, then a cosine to a tenth), so at equal steps the two arms stood at different points of the schedule. The plain arm made most of its steps late, with small steps; the beside arm made most of its steps early. Neither reading is the registered one under the registered conditions. Both give the same sign, and the end of training, where the two arms have nearly the same steps and the same seconds, gives it too. The decision is reported as not met, with this disclosure, and the test is not rerun: the question at a size that matters is E66b's, on a graphics card.

## What it says

Prediction 3 held strongly: trained on the loss of the join, the network alone is 0.91 bits per character worse than the same network trained alone. It did leave to the mixer what the mixer knows. The claim that failed is that this makes it the better partner. The reason is in the rule that prediction 3 rests on (`IlmTheory.Beside`: `joined_gradient_is_weighted`, `responsibility_le_one`, `responsibility_antitone`; `IlmTheory.Topics`: `share_after_le_one`, `share_after_antitone`, `share_after_le_of_behind`): on the loss of a join the network's slope at a token is its own slope times its share of the join's probability there, at most one, smaller the more the partner gives, and at most ε for a network that stands ε behind its partner. A network that begins from nothing beside a learner that already reads at 3.9 bits is behind almost everywhere, so it receives a fraction of the signal the same network receives alone, at every step, and the tokens it is spared are also the tokens from which a network learns the things that help it with the rest. The join can use what the plain network knows twice over; it cannot use what the beside network was never pushed to learn.

This agrees with what the workstation measured at MiniMind's size before its decision was withdrawn for another reason ([E66](training_beside_the_mixer_result.md)): given the same memory after training, the plain network came within 0.007 bits per character of the one trained beside it.

## What follows

* A joined model is as well made by training the two apart and joining them afterwards, at this size. The project's joins (the learner with MiniMind, [E64](view_mixer_result.md) to [E74](field_at_scale_result.md)) are of that kind already.
* The join still pays: 3.395 against 3.864 for the mixer alone and 3.912 for the network alone, about half a bit below either (0.47 and 0.52), from a network of 4.6 million parameters trained for two hours on a processor. The two hold different things, whichever way the network was trained.
* If a network is to be trained beside a learner, the theory names what to change: the slope must not be multiplied by a share that starts near nothing. A share that begins at the network's side and moves to the fitted value, or a loss that adds the network's own term to the join's, are the two forms; neither is tested here. [E66b](training_beside_the_mixer_like_text_protocol.md) asks the registered question at MiniMind's size on like text.
* Nothing from this test enters the article's argument. It is listed among the tests with its outcome.

## Limits

One network size, one run of each arm, two hours each, on a shared machine whose conditions were not those registered (above). The held-out text is the slice of MiniMind's own text, which the mixer reads after the training tokens while learning, as registered. No comparison with MiniMind's quality is made.
