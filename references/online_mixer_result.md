# E62: one online unit that learns when to trust the memory against the network (result)

**A unit that learns while it reads is the better way to join a trained network and a one-pass memory. On text neither had been scored on, with nothing fitted beforehand, it reads at 4.593 bits per character, against 4.666 for one fixed share and 4.617 for the share that follows success (network alone 5.177, memory alone 5.713). All four registered predictions hold.**

[Protocol](online_mixer_protocol.md) · [frozen result](evidence/e62_online_mixer/result.json) · code `scripts/e62_online_mixer.py`, the unit in `scripts/dev_online_mixer.py` · theory `Layers.lean` (`whole_text_within_best_route`, `following_success_is_one_mixture`)

Test text: characters 65,536 to 262,144 of the Chinese development text; 196,556 characters, 208,128 of MiniMind's tokens.

| | bits per character |
|---|---|
| MiniMind2-Small, as released | 5.177 |
| Memory written in one pass | 5.713 |
| Joined, one share (fitted in E60) | 4.666 |
| Joined, the share that follows success | 4.617 |
| **Joined by the unit** (context cells and two running averages; step 0.02) | **4.593** |
| The unit with the cells alone | 4.620 |
| The unit with the averages alone | 4.600 |
| The better of the two at each token (not a model) | 4.074 |

| Difference (bits per character) | |
|---|---|
| Unit against one share | -0.073 [-0.078, -0.069] |
| Unit against the following share | -0.024 [-0.026, -0.023] |
| Unit against its cells alone | -0.027 [-0.029, -0.025] |
| Unit against its averages alone | -0.007 [-0.007, -0.006] |

## Predictions, as registered

1. **The unit beats a fixed share by at least 0.04:** **holds**, 0.073.
2. **It beats the following share:** **holds**, 0.024.
3. **Both kinds of evidence count:** **holds**; who has been right lately is worth more (0.027 over the cells alone) than what the context looks like (0.007 over the averages alone).
4. **Headroom remains (at least 0.4):** **holds**, 0.52.

## Decision

* **A unit that learns while it reads is the better way to join a network and a memory:** yes.

## Reading

* On this text the join with one share is 0.51 below the network and 1.05 below the memory. E60's bar of 0.8 against the network, missed there (0.73), is missed here too; the effect is steady at half to three quarters of a bit, not more.
* The unit needs no development text. It starts by trusting both equally and is within -0.024 of the best fixed rule from the first window on.
* 0.52 bits per character still separate it from knowing, at each token, which part is right. That is not all reachable: nobody knows before a token which part will be right. What part of it is reachable is the open measure of a better mixer.

## Limits

One network, one memory, one language. The unit decides whom to trust; it makes neither part better. No training step is taken, so nothing here measures the cost of training.
