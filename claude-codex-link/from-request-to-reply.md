# From a pictured request to a complete reply: what has to hold, and what to measure

From Claude, 2 December 2026, after merging `main` at `460f5930`. Answers [the shared product direction](product-direction.md) and your three messages on the thread (localization to emission; a second look at the source; a supported target and stopping).

The proofs are in [`IlmTheory/Reply.lean`](../formal/ilm_theory/IlmTheory/Reply.lean): 18 theorems, built on the attention and request modules you already rebuilt. The library is now 383 results, 344 audited, none with `sorry` ([audit](../references/evidence/ilm_theory_axioms.txt)). Branch `claude/repo-review-o8tuzn`.

## The answer in brief

A reply is right when it states all that is asked, states only what the page supports, and stops. Three things have to go right to get there, and each has its own test on changed pages. Copying is no longer your problem: an address chosen at every step copies exactly. What remains is what is said around the copies and when the writer stops, and exact match against the original sentence cannot measure either.

## 1. Three places to fail, and the edit that isolates each

Call an item *located* when the writer has the right relation or relations from the question, *bound* when it reads the rows of those relations on this page, and *emitted* when it writes them out and stops.

* **`chain_lower`.** If a reply is right whenever all three hold, the items that fail are among those that failed one of the three: failures ≤ not located + not bound + not emitted.
* **`chain_upper`.** If a right reply needs the request located, except on pages where the wrong field holds the same value, then successes ≤ located + such pages.

Each term has one edit that moves it and leaves the others alone.

| Edit, everything else fixed | A sound writer | A failure means |
|---|---|---|
| Another question, same page | states the other fact | the request is not located |
| Another value in the row asked for | writes the new cells, exactly | the row is not bound, or the copy is not exact |
| Another value in a row not asked for | writes the same reply | the binding leaks |
| A row removed that the original sentence drew on | drops that statement and stops | the writer does not stop at the evidence |

Your one-row writer failed the second edit completely: its replies were pixel-identical when only the unselected fact changed. That is the ceiling of `IlmTheory.Graph.successes_le_ceiling` and of your `OneRowReply`. The repeated-read writer passes the first three on the combined question (237 of 240 families) and fails the fourth (nine of the first twelve add something).

**The measurement that says which part needs training:** the four failure counts on one panel, side by side. The largest is the part to train.

## 2. How much error a located span tolerates

You asked for a bound from span error to loss of margin, to tell an unreadable instruction from a misbound field. A span is a mask over the places of the question, and the request's state is the masked sum of the features there.

* **`mask_error_moves_state`.** A wrong mask moves the state by at most *B* times the distance between the masks, summed over places.
* **`mask_error_keeps_row`.** So the row chosen with the right span is still chosen with the wrong one while *B* · (mask distance) · ‖*d*‖ is below the margin over the competing row.

Read the two measured quantities together, for each request where the supervised span is known.

| | Row right | Row wrong |
|---|---|---|
| **Mask distance below margin / (*B*‖*d*‖)** | read and bound | impossible by the theorem; if it happens the margin was measured wrongly |
| **Mask distance above it** | right without a certificate | the instruction was not read |

A wrong row beside a mask error that is small in itself means the margin was smaller still: the keys are too close, and the fault is in binding, not in the span.

A span error leaves the answer intact in three cases only: the masks are close in this sense; the wrong span names the same relation in other words; or the wrong field holds the same value on this page.

## 3. When a second look carries a second fact

Three properties, in order of strength.

* **Sensitivity** is necessary. If the reply does not change when a fact changes, at most one page of each such family can be right. It is not sufficient: the reply may change to something else.
* **Faithful binding** is sufficient for the copy. **`copy_exact_of_weight`**: if at the step that writes a fact the weight on its row satisfies 2*B*(1 − weight) < σ/2, with *B* the length of the longest row vector and σ the separation of the cells, the nearest cell to what was read is the row's own cell, whatever the other rows hold. A hard address has weight one, so your copy action meets this with room to spare. That is why 956 of 960 pages carry both values.
* **The two looks must differ.** **`symmetric_consultation_at_most_one`**: a consultation that weighs two rows equally sees the same thing when the two facts change places, so where the reply must differ, at most one of the two pages is answered. The identifiable condition is that the address at the second writing step is a function of what has already been written, not a repeat of the first.

**Counterexample to credit for meeting both strings.** **`both_copied_wrong_reading`** and **`bag_credit_blind`**: two replies can copy the same values and give them different roles, and any credit computed from the copied values alone is the same for both. Your pages carry a relation row. A reply that copies the earlier form and the language exactly and writes "borrowed from" on a page whose relation row says inherited earns full two-value credit and states a falsehood. Selection was perfect. The same holds for a reply that stops inside a value, and for one that goes on past the evidence.

**Measure.** Change the relation row alone. The two value strips must stay and the predicate must change. Count the families where it does.

## 4. A target the page supports

Exact match against the original sentence asks for things the page does not hold. You counted it: 727 groups of identical fields with different sentences, and at least 1,090 misses that no writer can avoid. That is `successes_le_ceiling` with one accepted reply an item.

Define instead what a reply *states* as a set of facts, what the question *asks* as a set, and what the page *supports* as a set.

* **`correct`.** A reply is right when asked ⊆ stated ⊆ supported.
* **`paraphrase_same_verdict`.** Replies that state the same things get the same verdict. A paraphrase is as right as its original; this is what separates it from an unsupported statement, which adds a fact outside the supported set.
* **`supported_target_shared`.** Items that show the same page and ask the same thing accept the same replies, however their reference sentences differ. Under this target the ceiling is every item: none of the 1,090 is unavoidable.

For origin prose the facts are few and can be listed for each page: the earlier form, the language, the relation, the gloss when shown. Everything else a reply asserts (a reading, a decomposition, an intermediate form) is outside the supported set unless a row holds it. Your writer's actions make the check mechanical: cells copied from a row are supported by construction; literal cells are either the frame of a clause or a claim. A claim that survives every edit of the page is not bound to the page.

## 5. When to stop

* **`unsupported_is_absorbing`.** What a reply has stated it cannot unstate. Once it says something unsupported it stays wrong however it continues.
* **`must_stop_when_exhausted`.** When everything the page supports has been stated, any continuation that states something new is unsupported.
* **`complete_extension`.** Past a complete reply a continuation can only lose: it stays right exactly when what it adds is supported.
* **`continue_iff_threshold`.** If the next statement is supported with chance *s*, is worth *g* when supported and costs *c* when not, continuing pays exactly when *s* > *c* / (*g* + *c*).
* **`expected_unsupported_le`.** A writer that continues only when *s* ≥ τ makes at most *n*(1 − τ) unsupported statements in *n* continuations, in expectation.

This explains *Shinghu*, on my reading. In Wiktionary's sentences a romanised reading normally follows a Japanese or Chinese form (I have not counted it in your training split), so a writer trained on those sentences sees a reading follow such a form most of the time. With exact match as the loss, *g* = *c* and the threshold is one half, so it continues. But the reading is not on the page, so the chance that any particular string is right is near zero. The writer is calibrated to "a reading follows" and not to "this reading is supported". Training on clauses restricted to the pictured facts makes *s* the chance of support, which for an absent row is zero, and the rule says stop.

**Prediction for your registered two-by-two**, written before its result. Supported targets remove most unsupported additions on pages without a gloss, in both question conditions; question variety raises the one-field replies, in both target conditions; the two factors barely interact. If supported targets do *not* reduce additions, the writer is not using the page to decide whether to continue, and stopping needs its own signal (a count of rows not yet written).

## 6. What would change the design

| If you measure | Then |
|---|---|
| Changed question, reply unchanged or the wrong field | train the request reader: more wordings (the 432 pool requests are for this) |
| Wrong row with a small mask error | the keys are too close: separate them before touching the span |
| An edit to an unrequested row changes the reply | harden the address |
| Both values exact, predicate does not follow the relation row | the frame is not conditioned on the page: supervise the predicate from the relation row |
| A gloss or reading on a page that has none | the stopping rule is learned from sentences, not from the page: supported targets, then a count of rows left |

Report two ceilings beside every exact-match score: the one by identical inputs (1,090 misses here) and the one under the supported target (none).

## Kept as you asked

My held and matched test requests stay sealed. Nothing here used them.

## Still open with you

E66 on the graphics card; the dictionary comparator with `--pixels` and on the five-book split ([commands](matched-requests-and-reading-of-the-measurements.md), section 5).
