# E74: the learned field over the baseline's whole text (result)

Protocol: [field_at_scale_protocol.md](field_at_scale_protocol.md), registered before its script, after the results of E72, E73 and E75. Evidence: [`evidence/e74_field_at_scale/result.json`](evidence/e74_field_at_scale/result.json) (frozen), `slice.npz`, `writing.json`. Code: [`scripts/e74_field_at_scale.py`](../scripts/e74_field_at_scale.py). Run 2 December 2026.

**4 of 5 registered predictions held. The learned field joins the library's settings for a large Chinese text: yes.**

## What was run

E70's learner with the field of meaning images: the signs' company vectors (128 numbers a side) superposed at four time scales, read by learned units at every question (shared and by kind of last sign), the vectors of the last 16 signs learned while reading; over the same 298,838,002 tokens of MiniMind's pretraining text, once, every token predicted before it is learned from.

| Learner | The stretch, bits per token | The slice, bits per character | Joined with MiniMind | Gain over MiniMind [95%] | CPU-seconds | Peak GB |
|---|---:|---:|---:|---:|---:|---:|
| E70 | 3.935 | 2.989 | 2.167 | 0.167 | 12,715 | 7.33 |
| E74 | 3.706 | 2.826 | 2.151 | 0.184 | 28,725 | 9.93 |

MiniMind reads the slice at 2.335 bits per character. E74's gain over MiniMind: +0.184 [+0.175, +0.193].

| | Difference to E70 |
|---|---|
| The stretch (bits per token) | -0.229 [-0.230, -0.229] |
| The slice (bits per character) | -0.164 [-0.168, -0.158] |
| Joined with MiniMind (bits per character) | -0.017 [-0.018, -0.016] |

By stretches of 2²⁶ tokens (bits per token, minus E70): -0.187 | -0.227 | -0.238 | -0.234 | -0.228

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | On the stretch at most −0.10 bits per token against E70, the interval excluding zero | -0.229 [-0.230, -0.229]: held |
| 2 | The slice at 2.92 bits per character or below | 2.826: held |
| 3 | Joined with MiniMind, at least 0.175 below MiniMind | 0.184: held |
| 4 | Still at least 0.25 above MiniMind | 0.491 above: held |
| 5 | Cost: at most 2.0 times E70's CPU-seconds and 11 GB | 2.26 times, 9.93 GB: **failed** |

## What this says

* **The slice at 2.826 bits per character.** E70's learner read it at 2.989 and E65's at 3.104; MiniMind, which was trained on this text, reads it at 2.335. The learned field takes 0.164 bits per character off the slice and 0.229 bits per token off the stretch, more than twice the 0.10 asked for.
* **The gain does not fade over the whole text.** By stretches of 2²⁶ tokens it is −0.187, −0.227, −0.238, −0.234 and −0.228 bits per token against E70. At 2²⁶ tokens the learned field was 0.259 below the learner with the passage superposed (E73, 64 numbers a side) and wider vectors added 0.040 (E75). Over the whole text, with tables four times as large and on top of E70's compact cells and opening views, it is 0.229: about three quarters kept across two more doublings of the text.
* **Joined with MiniMind, 0.184 bits per character below the network alone** (E70: 0.167; E65: 0.146), with the learner's share at 0.25 where it had been 0.2. The prediction of 0.175 held, narrowly: its interval reaches down to 0.175. The learner improved by 0.164 on its own and the join by 0.017, so most of what the field learned the network already knew. That is what should happen as the learner approaches the network from below.
* **Still 0.49 bits per character above MiniMind.** The gap was 0.77 with E65's learner and 0.65 with E70's.
* **The cost prediction failed.** One pass took 28,725 CPU-seconds (8.0 hours on one core), 2.26 times E70's, where at most 2.0 was predicted; the peak was 9.93 GB, within the 11 predicted. The run shared four cores with up to three other jobs for most of its length, which slows a program bound by memory traffic, but the number is reported as measured. Per token the learner does about 101,000 arithmetic operations, learning included.
* **By its registered rule the learned field becomes part of the library's settings for a large Chinese text**, and this learner is the project's Chinese token model. Its writing is in `writing.json` beside E70's: clauses that read as Chinese, or as English, for a phrase or two, in the manner of the text it read, and no answer to the prompt. A learner at 2.83 bits per character does not yet write; that is the same gap, seen from the other side.
* **What comes next is already registered.** Pairs of signs with vectors of their own (E77) and a vector for each sign at each time scale (E78), both at 2²⁶ tokens on the cheaper readout of E76. In development the two, with the field cleared at passage ends, add about 0.2 bits per token to what E74 has.

## Disclosures

* **The run was killed once and resumed.** At 12:40 UTC on 2 December the machine's memory limit killed the run at about 171 million tokens: E76's assembly and a queued development arm had started beside it. It resumed from the state saved at 167,772,160 tokens, as the script provides; the per-token bits before that point are the ones first computed, and the CPU-seconds reported are those of the saved progress plus the resumed run (the 3.6 million tokens read twice are counted once). The chain's first assembly and writing steps failed for want of the run and were repeated.
* **Other work ran beside it** on the same four cores for most of its 10 hours: E76's arm (2.5 GB), and development arms of `scripts/dev_facts_at_scale.py` one to three at a time (the list with times is in `data/e74/beside.log` on the machine that ran it: gains, wider vectors, pairs, triples, characters, English, a vector a scale, attention). CPU-seconds are process time and are little affected; the peak memory is the process's own.
* The library gained options while the run was in memory (`field_sign_gain`, `field_pairs`, `field_triples`, `field_words`, `field_scale_vectors`, `field_attention`); each was checked bit-identical to its predecessor with the option off, and the run used the kernel it started with. Assembly and writing use the library as it now stands.
* **The writing step was killed once, too.** As first written it copied the token stream twice beside the learner's 8.8 GB of tables and exceeded the machine's 14 GB even alone (16:27 UTC). `scripts/write_with_token_learner.py --mmap` now keeps the tables and the stream on disk, reads only the pages it touches and writes none back; the sample was made that way, beside the arms of E77 and E78, with the same prompts, temperature and seeds as E70's. The saved state was not changed by it.
