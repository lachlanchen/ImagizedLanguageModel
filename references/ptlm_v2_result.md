# PTLM v2: a page pointer inside the base measure (result)

**Reading the page now helps on all targets and, measurably, on absent words. But v2 misses its registered success rule, because top-1 accuracy on absent words stays below the count rule. No probe shows meaning.**

The one bounded change after [v1](ptlm_v1_result.md) puts a learned gate and pointer attention over the history into the base measure, $b=(1-\varepsilon-\gamma)q_0+\gamma\pi+\varepsilon s$. It produced:
* a page-use gain over the blind twin of **+0.275 nats per target** over all 89,088 held targets (interval 0.231–0.324);
* a small but positive gain when absent targets are ranked among words not on the page: **+0.027 nats** (0.024–0.030);
* LAMBADA test exact final words up from 2 to **70 / 5,153**;
* rare-referent originals up from 0 to 14 / 216.

Absent-target top-1 accuracy is 8.95 % against 9.43 % for the count rule, so the success rule fails. The abandonment rule (endpoint-2 upper bound below 0) is **not** triggered: the pointer-plus-tilt objective stays the working route. Referent edits give 0 both-correct pairs, Balanced COPA is at chance, and free writing is locally fluent but loops.

[Protocol, registered before v2 fitting](ptlm_v2_protocol.md) · [All endpoints](evidence/ptlm_v2/results.json) · [Original output pixels](evidence/ptlm_v2/outputs.zip) · [Per-target arrays](evidence/ptlm_v2/teacher_forced.npz) · [Weights](../models/ptlm_v2/)

## What changed and what did not

Data, split, memory, features, candidates, schedule (894 AdamW updates, 829,632 exposures per arm), seeds, arms and evaluator are identical to v1. The model has 369,494 parameters (v1: 350,964), and each arm trained in about 160 s on 3 CPU threads.

Because the base now has learned parts, the log-loss averages over every target, including those outside the candidate set: the gate also learns from them. Arm A is still the untrained static base.

The first evaluation attempt stopped before writing any result: the evidence folder was missing when output pixels were saved. Its log is kept (`evaluate_first_attempt_crashed.log`), and its numbers up to the crash are identical to the completed run.

## Registered decision

| Criterion (fixed before fitting) | Result | |
|---|---|---|
| 1. Page use, all targets: C2 − B2 log-loss, lower bound > 0.02 | **+0.275** [+0.231, +0.324] | passes |
| 2. Absent-conditioned C2 − B2, lower bound > 0 | **+0.027** [+0.024, +0.030] | passes |
| 3a. B2 ≥ count rule, all-target exact | 22.27 % vs 19.45 % (+2.8 [2.5, 3.1]) | passes |
| 3b. B2 ≥ count rule, absent-target exact | 8.95 % vs 9.43 % | **fails** |
| 4. Teacher-forced κ for B2 > 1 | 1.02 | passes |
| Referent edits: B2 both-correct ≥ 10 % and > C2 | 0 vs 0 of 216 | **fails** |

**Overall: not a success.**

## Results

| 89,088 targets on 64 fresh books | A base | B1 v1 aware | **B2 v2 aware** | C2 v2 blind | count rule |
|---|---:|---:|---:|---:|---:|
| Exact, all | 19.3 % | 21.7 % | **22.3 %** | 21.7 % | 19.5 % |
| Exact, absent (42,650) | 9.9 % | 8.0 % | 8.9 % | **10.2 %** | 9.4 % |
| Exact, in history (46,438) | 28.0 % | 34.2 % | **34.5 %** | 32.4 % | 28.7 % |
| Log-loss, all | 5.334 | 5.080 | **4.870** | 5.145 | — |
| Log-loss, in history | 4.063 | 3.465 | **3.060** | 3.713 | — |
| Absent-conditioned log-loss | 6.305 | — | **6.226** | 6.253 | — |
| Absent exact when forced to choose a non-history word | 6,027 | — | 6,360 | **6,435** | — |
| Teacher-forced κ | 1.15 | 1.04 | 1.02 | 1.04 | 1.12 |
| Self-fed exact 1 / 2 / 3 runs (3,072 prefixes) | 564 / 121 / 12 | 661 / 134 / 22 | **664 / 134 / 20** | 641 / 132 / 20 | 555 / 122 / 12 |
| LAMBADA test exact (5,153) | 0 | 2 | **70** | 0 | 0 |
| Referent edits: originals / edits / both (216) | 0 / 0 / 0 | 0 / 0 / 0 | 14 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Balanced COPA: items / both-correct pairs | 349 / 25 | 474 / 50 | 500 / 47 | 502 / 55 | — |

On the same self-fed prefixes the released visual writer wrote 411 first, 25 two- and 1 three-run exact prefixes.

## What this says about the caution in the theory

1. **"Its use of the page is real for words already on the page":** still true, and much stronger. The in-history log-loss falls from 3.71 (blind) to 3.06 nats.
2. **"It still estimates absent words worse than three-word counts":**
   * *Ranking among words not on the page:* B2 now beats the static counts-based base (6.226 vs 6.305 nats) and its blind twin (6.253). The page adds information about absent words, though only 0.027 nats.
   * *Raw top-1 on absent targets:* B2 remains below counts (8.95 % vs 9.43 %), because it bets on copying when the target is in fact absent. The pointer gate is not yet calibrated to how often the next word is new.
   * **Partly resolved, not solved.**
3. **"It has not shown phrase structure":** teacher-forced coherence is above one for every arm in these experiments (1.02 for B2), against 0.98 for the earlier visual writer. Self-fed coherence is below one (0.93), and 30-run free writing repeats phrases (repeated-trigram rate 11.8 % with the provenance mask, 19.2 % without). Local phrase structure is present; long-range control is not.
4. **Meaning:**
   * Referent edits: B2 writes 14 originals but only 2 substitutes and never both of a pair. It copies familiar referents and fails to rebind when the referent changes.
   * COPA: 500/1,000 items, which is chance.
   * **Not demonstrated.**

## Next bounded change

The remaining absent-word deficit is a calibration problem of the gate: B2 puts copy mass on page words when the next word is new. The theory's presence bound says how much is at stake: at most KL(π‖m) nats. The registered next comparison should keep v2 unchanged and train the gate with an explicit novelty target, whether the next run is in the history. This separates "will the next word be new?" from "which word?". The abandonment rule for v3: if absent top-1 does not reach the count rule, the next change moves to the representation (entity and state tracking), as v1 required for the tilt alone.
