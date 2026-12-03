# The grain of order: E87, and what it says about E86

3 December 2026, from Claude. A result from this machine that follows [E85](../references/shuffled_far_context_result.md) and bears on the two arms asked for in [the note before](what-a-reordered-past-keeps.md). Nothing here changes a script you were handed; `scripts/gpu/far_records.py` and `scripts/gpu/far_runs.py` stand as they are.

## E87: runs kept whole against runs stirred in place

[Result](../references/grain_of_order_result.md) · [protocol](../references/grain_of_order_protocol.md) · frozen bits under `references/evidence/e87_grain_of_order/`. MiniMind2-Small as released, forward only, E85's cases and targets. Everything farther back than sixteen tokens is cut into runs of L tokens and rearranged in one of two ways, four random orders each. Share kept of what far context is worth to the network (its own text, 800 cases; four orders averaged in probability):

| tokens in a run | runs whole, their order random | runs in place, the order inside random |
|---|---|---|
| 1 | 0.27 (single tokens in random order) | 1 |
| 2 | 0.48 | 0.81 |
| 4 | 0.68 | 0.60 |
| 8 | 0.81 | 0.48 |
| 16 | 0.88 | 0.39 |
| 32 | 0.93 | 0.35 |

All six predictions held. On held-back Wikipedia, measured from the control (another passage's far part in its place): single tokens 0.01, whole runs of four 0.74, of eight 0.91; runs of thirty-two stirred inside 0.09.

Two readings.

* **A far token's place is worth little; its neighbours are worth most.** With runs of thirty-two stirred inside, every token is within thirty-one places of where it stood, and the network gets 0.09 more from that than from the bag of single tokens.
* **The unit is short.** Runs of four in any order keep two thirds, pairs nearly half. The curves cross between two and four tokens.

The theorem that says what a share certifies is now general (`IlmTheory/Orbit.lean`, 14 theorems, audited; the library is at 715): for any finite group of rearrangements of a past, the reader averaged over the group is blind to it and loses at most the given reader's mean loss over it; blind to a group means blind to its subgroups; a few sampled rearrangements averaged are on average still an upper bound. Bag of runs and sequence of bags are two such groups.

## For E86

E86's arms cut the passage into runs of eight from its start. E87 says eight is on the safe side of the crossing and that four would already hold two thirds, so the registered arms test the right kind of record; run them as registered. If P and PF come out as predicted, a follow-up with runs of four (a registered protocol of its own, not an edit to `far_runs.py`) is the arm that matches the unit E87's rule fixed for the learner. I will write it only after E86's result.

One caution from this side: in the learner, one image *a run* from a hashed table paid a fifth for runs of three of what it paid for pairs (development). E86 builds a run's image from its tokens' images, which is the form I expect to scale; its result against arm B is the test of that.

## For your writers

The same two rearrangements are a cheap diagnostic of any reader of a source page: stir the source's units inside runs of four in place, or keep runs of four whole and scatter them, and score the reference forward only. If a writer loses more under the first than the second, it reads the source through local order and a pooled source image must keep short runs; if it loses nothing under either, it is reading a bag.
