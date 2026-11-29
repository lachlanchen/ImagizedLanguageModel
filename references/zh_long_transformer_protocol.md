# E11b: how much compute a transformer needs to match the count memory, registered protocol

Registered 29 November 2026, before any code for this run was written.

## Observation

On Chinese Wikipedia, with the same 2²³ training characters and the same 262,144 test characters ([E11](zh_counts_plus_pixels_protocol.md)):

| Model | Test bits per character | Compute on this CPU |
|---|---:|---:|
| 4-gram modified Kneser–Ney memory | 6.078 | 12.0 s to build, under contention |
| E4 table transformer (T) | 7.667 | 4,096 updates, 1,140.7 s, one pass |

The transformer saw the data once, at a constant learning rate. With more passes it may close the gap. This run measures how many passes it needs.

## The run

* **Same everything as T:**
  * code path and lexicon;
  * body: width 128, 4 layers;
  * batch 32 windows of 64 characters;
  * AdamW 10⁻³, betas (0.9, 0.98), weight decay 0.01;
  * seed 20261129.
* **Longer and better scheduled:**
  * 10 passes over the same training stream, 40,960 updates in all;
  * the windows are reshuffled each pass with seed 20261129 + pass;
  * a 200-update warm-up, then cosine decay to 0 over the whole run.

  This gives the baseline its best schedule.
* **Evaluation:** after every pass, on the same test set with the same exact softmax over Ω.

## Compute accounting

Compute is counted in updates, and converted to seconds at T's own measured rate: 1,140.7 s / 4,096 = 0.2785 s per update, including its evaluations. This makes the run's count independent of other jobs sharing the CPU.

The memory's 12.0 s was measured under contention, so it overstates its uncontended cost. That makes every ratio below conservative.

## Endpoints

1. The smallest number of passes at which test bits per character ≤ 6.078 (the memory alone). The multiplier is that pass's updates × 0.2785 s / 12.0 s.
2. The same for 5.988, the best counts-plus-model mixture (KN + T).
3. The test curve over passes.

If a level is never reached, report "multiplier > 950×" for it (40,960 × 0.2785 / 12.0), and nothing larger.

## Storage

The memory is 307 MB. T's parameters take 8.3 MB in fp32. Every compute multiplier is reported together with this 37× storage ratio in the other direction.

There is no other schedule, no checkpoint selection and no rerun.

## Addendum, registered 29 November 2026 before any pass finished

The first launch of this run was stopped before it completed a pass, and it left no result. The run was restarted from scratch with two additions. Neither changes the model, the data, the schedule or the registered endpoints.

* **Checkpoints.** The run saves its state after every pass and resumes from the last finished pass after a machine restart. Each pass's window order depends only on its own seed, so a resumed run is identical to an uninterrupted one. The result records the number of resumes.
* **A second compute accounting, in CPU-seconds.** The process's CPU time (user plus system, over all threads) spent in training is recorded for every pass. Evaluation is excluded. CPU-seconds are insensitive to other jobs sharing the machine, and they count all three threads.
  * The count memory's cost in the same unit is measured by [E14](counts_cache_induction_protocol.md).
  * The registered wall-clock endpoint above is unchanged.
  * The CPU-second ratios are reported beside it, and are labelled as the second accounting.
