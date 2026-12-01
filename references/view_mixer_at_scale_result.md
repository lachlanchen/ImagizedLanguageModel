# E65: the view mixer over the baseline's whole text, in one pass (result)

Protocol: [view_mixer_at_scale_protocol.md](view_mixer_at_scale_protocol.md), registered before the test code and amended before the run (the join). Evidence: [`evidence/e65_view_mixer_at_scale/result.json`](evidence/e65_view_mixer_at_scale/result.json) (frozen), `slice.npz`. Code: [`scripts/e65_view_mixer_at_scale.py`](../scripts/e65_view_mixer_at_scale.py). Run 1 December 2026.

**4 of 5 registered predictions held. One-pass local learning keeps improving at the baseline's scale: not by the registered rule. It reaches the baseline's quality: no.**

## What was run

The learner of E64, with its settings for Chinese and its tables unchanged, read all 487,761,944 characters of MiniMind's pretraining file once, in file order, every character predicted before it was learned from. Its signs and their code were fixed from the first 8,388,606 characters; a character not among them (1,219,997 in the whole text) is charged a further 20.09 bits. The pass took 4.3 CPU-hours on one core and 7.0 GB.

The slice (`test_own.txt`, 262,145 characters) stands 401,818,515 characters into the text. When the pass reached it, the learner read it at **3.162 bits per character** (3.130 before the charge for unknown characters). After the first 2% of the text (E64) it had read the same slice at 3.808. MiniMind, trained on the whole text and on the slice itself, reads it at 2.335.

## The curve, on the same slice

At each power of two the learner's state was saved, it read the slice, and its state was restored.

| Characters read before the slice | Bits per character on the slice | Fall since the row above |
|---:|---:|---:|
| 1,048,576 | 4.220 |  |
| 2,097,152 | 4.069 | 0.150 |
| 4,194,304 | 3.936 | 0.133 |
| 8,388,608 | 3.807 | 0.129 |
| 16,777,216 | 3.710 | 0.097 |
| 33,554,432 | 3.711 | -0.001 |
| 67,108,864 | 3.633 | 0.078 |
| 134,217,728 | 3.396 | 0.236 |
| 268,435,456 | 3.480 | -0.084 |
| 401,818,515 (the slice in place) | 3.162 | |

## Joined with MiniMind

As amended before the run: a second learner of the same kind with MiniMind's tokens as its signs read the token stream of the same text up to the end of the slice (298,838,002 tokens, 3.2 CPU-hours). It reads the slice at 3.104 bits per character (3.860 after 2% of the text). Mixed with MiniMind token by token, with the share 0.2 chosen on the 262,144 characters before the slice, the two read the slice at **2.188**: 0.146 below MiniMind alone [0.138, 0.154] (at 2% of the text: 0.057). The learner is the better of the two on 27% of tokens; the better of the two at each token would give 1.893.

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | From 2²³ to 2²⁸ characters the loss on the slice falls by at least 0.5 in all and by at least 0.05 at every doubling | 0.327 in all; smallest step -0.084: **failed** |
| 2 | The slice read at 3.30 or below | 3.162: held |
| 3 | Still at least 0.4 above MiniMind | 0.828 above: held |
| 4 | The valid join at least 0.10 below MiniMind alone, and more than at 2% of the text (0.057) | 0.146: held |
| 5 | The pass under 6 CPU-hours and 10 GB | 4.3 hours, 7.0 GB: held |

## What this says

* **More text paid, then stopped paying on this slice.** From 2²⁰ to 2²⁴ characters each doubling was worth 0.10 to 0.15 bits per character; from 2²⁴ on the steps were −0.001, 0.078, 0.236 and −0.084. The learner's tables, fixed at 5 GB, overflow at this scale (exact counts laid over the token learner gain a further 0.18: [first principles, 7f](first_principles_of_efficient_language_learning.md)), which is the remedy registered as [E68](memory_used_better_protocol.md).
* **Where the learner stands in the text matters as much as how much it has read.** Each point of the curve is the slice read by a learner whose last text was the text at 2^k characters; read in place, after the text that stands just before it, the slice costs 3.162, less than at any point of the curve. The file is not shuffled: neighbouring records are alike, and the learner's views of recent signs, of the stretch and its match table use them. The fall per doubling registered in prediction 1 therefore mixes the amount of text with which text was read last.
* **The valid join with MiniMind grew from 0.057 to 0.146** bits per character: at the network's own scale the counting learner holds more that the network does not, on its own training text.
* **It is still 0.83 bits per character behind MiniMind.** After the run, MiniMind given only its last 16 tokens reads the slice about as well as the token learner does with everything ([first principles, 7f](first_principles_of_efficient_language_learning.md)): the network's lead is made 16 to a few hundred tokens back.

## Disclosures

* Both passes were stopped by the machine's limits and resumed. The disk could not hold two saved states of 5 GB, so the passes were run one after the other and the state is written in place every 2²⁶ signs instead of every 2²⁴; once a character state had to be deleted to free disk and that pass began again from the start. The last stop came on 1 December at 14:02, when development runs of the same session beside it took the machine's memory; the character pass resumed from its state saved at 67,108,864 characters. A pass resumed from a saved state gives the same numbers as one never stopped, since the state holds everything the learner keeps.
* While the run was under way the library gained options (compact cells, memories of single followers, the passage superposed, views of how a passage began). With them off it is bit-identical to the earlier library (checked for both settings, for reading with and without learning, for writing, and for a state saved by the earlier library and continued by the later one); this run uses none of them.
* The tables are those of E64 (2²⁴ and 2²⁶ cells a view). At fifty times the text they overflow: exact counts of all the text, laid over the token learner after the run, gain a further 0.18 bits per character ([first principles, 7f](first_principles_of_efficient_language_learning.md)).
* MiniMind was trained on the slice; the learner had not read it before it reached it. The comparison favours MiniMind.
* The learner goes on learning as it reads the slice, each character after it has been predicted.
* After the run, in development and on this slice: given only its last 16 tokens, MiniMind reads the slice as well as the token learner does with everything; its lead is made further back.
