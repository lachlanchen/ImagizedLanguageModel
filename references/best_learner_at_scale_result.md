# E70: the learner as developed on 1 December, over the baseline's whole text (result)

Protocol: [best_learner_at_scale_protocol.md](best_learner_at_scale_protocol.md), registered before its script and before E68's and E69's numbers were seen. Evidence: [`evidence/e70_best_learner_at_scale/result.json`](evidence/e70_best_learner_at_scale/result.json) (frozen), `slice.npz`. Code: [`scripts/e70_best_learner_at_scale.py`](../scripts/e70_best_learner_at_scale.py). Run 1 and 2 December 2026.

**2 of 5 registered predictions held. These become the library's settings for a large Chinese text: no, by the registered rule.**

## What was run

The token learner of E65 with three changes (compact cells with admission and E68's layout; the passage superposed, `bag=16`; views of how the passage began), over the same 298,838,002 tokens of MiniMind's pretraining text, once, every token predicted before it is learned from.

| Learner | The stretch, bits per token | The slice, bits per character | Joined with MiniMind | Gain over MiniMind [95%] | CPU-seconds | Peak GB |
|---|---:|---:|---:|---:|---:|---:|
| E65's token learner | 4.082 | 3.104 | 2.188 | 0.146 | 11,489 | 7.35 |
| E70 | 3.935 | 2.989 | 2.167 | 0.167 | 12,715 | 7.33 |

MiniMind reads the slice at 2.335 bits per character. E70's gain over MiniMind: +0.167 [+0.159, +0.176].

| | Difference to E65's learner |
|---|---|
| The stretch (bits per token) | -0.147 [-0.147, -0.146] |
| The slice (bits per character) | -0.115 [-0.122, -0.108] |
| Joined with MiniMind (bits per character) | -0.021 [-0.023, -0.019] |

By stretches of 2²⁶ tokens (bits per token, minus E65's learner): -0.098 | -0.140 | -0.174 | -0.148 | -0.148

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | The slice at 2.90 bits per character or below | 2.989: **failed** |
| 2 | Still at least 0.3 above MiniMind (2.635 or above) | 0.655 above: held |
| 3 | Joined with MiniMind, at least 0.04 more gain than E65's learner | 0.167 against 0.146: **failed** |
| 4 | On the stretch at least 0.30 bits per token below E65's learner, the interval excluding zero | -0.147 [-0.147, -0.146]: **failed** |
| 5 | Cost: at most 1.6 times E65's CPU-seconds and 7.5 GB | 1.11 times, 7.33 GB: held |

## What this says

* **The first learner under 3 bits per character on the slice.** With the three changes together the counting learner reads the slice at 2.989 bits per character, 0.115 below E65's token learner (3.104) and 0.047 below the memory used better alone (E68: 3.036), at 1.11 times E65's CPU-seconds (3.5 CPU-hours on one core) and the same memory (7.3 GB). On the final stretch it is 0.147 bits per token below E65's learner, steady from the second stretch of 67 million tokens on.
* **The counted gains add, and they are small.** The memory used better gave −0.100 on this stretch (E68) and the passage superposed −0.054 on an earlier one (E69); together with the views of the passage's opening they give −0.147. The prediction of −0.30 on the stretch and of 2.90 on the slice, set from development early in the stream, failed again for the reason E68 and E69 found: small tables early in the text overstate a gain.
* **Still 0.655 bits per character above MiniMind**, which was trained on this text. Joined with MiniMind token by token, the learner lowers the network's loss by 0.167 [0.159, 0.176] bits per character, 0.021 more than E65's learner (0.04 more was predicted): what it holds that the network lacks grows slowly as it gets better.
* What is left is not memory. Sections 7f to 7h of the first-principles note locate the gap in generalisation over the passage, which counted views do not do; the field of meaning images (E72) and the vectors learned while reading (E73) are the steps taken at it. By its registered rule E70's settings do not become the library's settings for a large Chinese text; they stay options.

## Writing

The learner after all 298.8 million tokens, given four prompts as a new passage and drawing 120 tokens at temperature 0.8 ([`evidence/e70_best_learner_at_scale/writing.json`](evidence/e70_best_learner_at_scale/writing.json), `scripts/write_with_token_learner.py`), writes locally fluent Chinese phrases (lists, bold headings, phrases of advice and of technical text, as in MiniMind's corpus) that do not follow the prompt and do not hold together across sentences. That is what its numbers say: it is as good as the network over the last sixteen tokens and has nothing that carries a passage. Its final state (5.4 GB) was removed after this sample to make room for E74's.

## Disclosures

* The run was stopped three times before it finished: by the machine's memory limit at about 23:47 on 1 December (a development check of the same session ran beside it), and by restarts of the machine at about 01:10 and 02:00 on 2 December. Each time it resumed from its last saved state (at 67,108,864 tokens, then twice at 134,217,728); a pass resumed from a saved state gives the same numbers as one never stopped. After the last restart its save interval was shortened from 2²⁶ to 2²⁵ tokens, and it was stopped by the session three minutes after resuming and resumed again from the same state so that the new interval applied. No number of the slice had been seen at any of these points.
* While it ran, the library gained further options (meaning classes, the field of meaning images, readouts by kind, single-precision field weights, vectors learned while reading), each checked bit-identical with the option off before it was installed; this run uses none of them.
* The slice is not fresh (read by E64, E65 and E67; the diagnostics of 1 December were made on it); MiniMind was trained on it.
* The three parts of the change are not told apart here; E68 and E69 measured the first two separately.
