# E68: the same memory used better, over the baseline's whole text (result)

Protocol: [memory_used_better_protocol.md](memory_used_better_protocol.md), registered before its script and before any arm ran. Evidence: [`evidence/e68_memory_used_better/result.json`](evidence/e68_memory_used_better/result.json) (frozen), `slice.npz`. Code: [`scripts/e68_memory_used_better.py`](../scripts/e68_memory_used_better.py), the options `compact=2` and `more_bits=` of [`ilm/mixer.py`](../ilm/mixer.py), the theorems of `IlmTheory.Compact`. Run 1 and 2 December 2026.

**2 of 5 registered predictions held. Compact cells with admission and this layout become the library's settings for a large text: no, by the registered rule.**

## What was run

Three token learners over the same 298,838,002 tokens of MiniMind's pretraining text, once, every token predicted before it is learned from: E65's (done before), and two with compact cells with admission and the table layout of the protocol, one with E65's memory (full) and one with half of it.

| Learner | The stretch, bits per token | The slice, bits per character | Joined with MiniMind | Gain over MiniMind | CPU-seconds | Peak GB |
|---|---:|---:|---:|---:|---:|---:|
| E65's token learner | 4.082 | 3.104 | 2.188 | 0.146 | 11,489 | 7.35 |
| full: compact cells, the layout, E65's memory | 3.981 | 3.036 | 2.174 | 0.161 | 8,701 | 7.20 |
| half: the same with half the memory | 4.081 | 3.121 | 2.185 | 0.149 | 9,662 | 4.35 |

MiniMind reads the slice at 2.335 bits per character. Cells in use at the end: full 74% (32% keeping a single follower), half 89% (37%).

Differences to E65's learner, token by token:

| | The stretch (bits per token) | The slice (bits per character) |
|---|---|---|
| full | -0.100 [-0.101, -0.100] | -0.068 [-0.076, -0.060] |
| half | -0.001 [-0.001, -0.000] | +0.017 [+0.010, +0.023] |

By stretches of 2²⁵ tokens from the start (bits per token, minus E65's learner):

full: -0.021 | -0.019 | -0.061 | -0.096 | -0.118 | -0.094 | -0.099 | -0.096

half: +0.036 | +0.051 | +0.009 | -0.003 | -0.012 | +0.001 | +0.001 | -0.004

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | On the stretch the full arm at least 0.15 bits per token below E65, the interval excluding zero | -0.100 [-0.101, -0.100]: **failed** |
| 2 | On the stretch the half arm no worse than E65 (mean at most zero) | -0.001: held |
| 3 | The slice at least 0.08 below E65's learner (3.024 or below) | 3.036: **failed** |
| 4 | Joined with MiniMind, at least 0.02 more gain than E65's learner | 0.161 against 0.146: **failed** |
| 5 | Cost: full at most 1.1 times E65's CPU-seconds and 8 GB; half at most 5.5 GB | 0.76 times, 7.20 GB; half 4.35 GB: held |

## What this says

* **Half the memory does what all of it did.** With compact cells and the layout, a learner with half of E65's tables reads the final stretch exactly as well as E65's learner with all of them (−0.0007 bits per token) and the slice within 0.017 bits per character. That is a halving of memory at equal quality, the one registered claim of this kind the project has.
* **With the same memory it is better, and cheaper.** The full arm is 0.100 bits per token below E65's learner on the stretch, 0.068 per character on the slice, and it took 24% fewer CPU-seconds (a context with one follower is looked up once instead of question by question). The gain grows as the tables fill: −0.02 in the first 67 million tokens, about −0.10 from the fourth stretch of 33.5 million on.
* **Less than predicted.** The predictions, set from development on 16.8 million tokens with small tables, asked for 0.15 on the stretch and 0.08 on the slice; the result is two thirds of that. Joined with MiniMind the full arm gains 0.161 against E65's 0.146 (0.02 more was predicted). By the registered rule these settings do not become the library's settings for a large text; they stay options, and E70 uses them.
* Exact counts of all the text had been worth 0.18 bits per character over E65's learner; the same memory used better recovers 0.068 of it. Most of the memory's loss is still there.

## Disclosures

* The half arm read all 298,838,002 tokens and saved every token's bits; it was then stopped by the machine's memory limit while counting its cells all at once, before writing its finishing record. That record was written afterwards from its last log line (CPU-seconds and peak memory, rounded) and its shares of cells counted from its state saved at 268,435,456 tokens. The scripts now count cells a piece at a time.
* The full arm was first started at 18:02 on 1 December, stopped after 26 seconds to make that change, restarted, and then lost to a restart of the machine at about 18:45 before its first saved state; it was run again from the start at 21:39. No arm's number had been seen at any of these points.
* The arms ran beside other registered runs (E65's character pass, E69, E70), so CPU-seconds were measured under contention.
* The two parts of the change (compact cells with admission; the layout) are not told apart at full scale; the protocol's development table is the only evidence for each alone.
