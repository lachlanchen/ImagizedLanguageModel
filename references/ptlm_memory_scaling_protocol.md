# E10: scaling the count memory with data, registered protocol

Registered 29 November 2026, before any code for this comparison was written and before any model was fitted.

## Why

* **Counting stores text cheaply.** The count memory stores text in one pass at a few integer operations per token. A transformer must absorb the same text through gradient steps, at about 6P FLOPs per token per pass.
* **The memory already beats the transformer.** The bare memory, built in 64 s, already reaches 5.33 nats and 19.3 % top-1 on the held books. A 17.8 M-parameter transformer stays below that after 3,584 s, at 5.36 nats and 17.1 % (E3, read post hoc).
* **Data is the natural axis.** If more memory data improves PTLM at almost unchanged gradient compute, then data is where the system's advantage grows.

E6 showed that the pruned memory is 7.3× smaller with no loss of quality, which makes a larger memory affordable.

## One bounded change

**More books in the memory.** It is built from:
* M, the 640 books used so far;
* every other book of the pinned shard `train-00000-of-00002` that is not in H (held) or T (tilt-training): 387 books;
* every book of `train-00001-of-00002` (same LAMBADA training corpus, revision `5953bd9`; sha256 `0020cbca…72e5e`) whose text hash differs from every H and T book.

That is about 2,358 books, 3.7× the memory text.

**Construction:**
* The memory is built exactly as v3p's: interpolated Kneser–Ney of order 4, d = 0.75, then the E6 count-1 cutoff at orders 4 and 3 with exact renormalisation. Counting is done in book chunks and merged, which gives identical counts.
* The vocabulary keeps every existing id. New run types are appended, with letters, lengths and spelling log-probabilities computed by the frozen spelling route.
* The idf feature is recomputed over the new memory books, since it is part of the memory.

Everything else is v3p, unchanged:
* the H and T examples (identical ids);
* the 894-update schedule, seed and arms;
* the evaluator.

The new arm is called **v3x**.

## Endpoints

1. Paired v3x − v3p log-loss and exact top-1 (64-book bootstrap): overall, on absent targets and on present targets.
2. The same for the base alone (arm A).
3. All v3 endpoints.
4. Memory build seconds on this CPU, model memory bytes, and the gradient-training seconds.

## Decision

* **Memory data pays** if the v3x − v3p all-target log-loss has upper bound below 0. Report the quality gained per added counting second, and E3's comparison at the new quality: PTLM's total build-plus-fit time against the transformer's 16× budget.
* **Otherwise,** the memory has saturated at this domain size, and the next lever is the learned correction.

There is no checkpoint selection and no seed rerun unless every arm is rerun and reported.
