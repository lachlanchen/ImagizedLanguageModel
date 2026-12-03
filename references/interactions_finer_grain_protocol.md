# E81: do far signs still add at a finer grain, and for three signs? (registered protocol)

Registered 3 December 2026, before the script was written and before any count named below was made.

## Observed limit

The measurement behind the article's fourth figure (`references/evidence/interactions_by_distance/`, made in development and not registered) says that within about eight signs a fifth to a half of what two past signs tell about the next is not a sum, and that from sixteen signs back it is a sum to within 3%. The independent referee's report (`article_referee_report_20261203.md`, weakness 3) names what that measurement cannot carry: it is of two signs at a time; the signs are grouped into at most 64 kinds; it was not registered; and it has no noise floor. The article's design rule (counts near, a sum far, no keeps or attention over far signs) rests on it.

## The one change

The same measurement (`scripts/measure_interactions_by_distance.py`: for two past positions, the best model that is a term for each sign, against the table of the two together backed off to that model, both scored on held-out text) is repeated with the grain made finer and the number of past signs raised to three. Everything else is held: MiniMind's token stream, kinds taken from the first turns of each token's path in the tree by likeness, the back-off chosen on a third stretch.

So that a finer table is not starved, the fitting stretch is eight times longer: tokens 0 to 2^28 to fit, the next 2^22 to choose the back-off, the next 2^22 to score. (The frozen measurement fitted on 2^25.) The estimate is a lower bound on the interaction in the text at each grain, because a table can only be learned as well as the text allows; the bridge below says how much the longer stretch moves it.

## What is measured

**Pairs**, at the consecutive distances of the article's figure: (1,2), (2,3), (3,4), (4,6), (6,8), (8,12), (12,16), (16,24), (24,32), (32,48), (48,64) signs back.

* **T64 (the bridge):** kinds by place at six turns, as in the frozen measurement, on the new stretches.
* **T256:** kinds by place (near company) at eight turns: about 256 kinds.
* **P256:** kinds by topic (far company) at eight turns.
* **The floor:** each of the three again with the farther sign's stream replaced by a random permutation of itself (seed 0), which leaves every count of that sign and removes all it could say with the nearer one. What the estimator then reports as needing both is its own noise.

For every pair: what the two tell together (bits per sign below the next kind's base rate), the part that needs both (loss of the sum minus loss of the backed-off table), its standard error over the scored signs, and its share.

**Three signs**, at 32 kinds (five turns), by place and by topic, at the triples (1,2,3), (1,2,4), (1,4,8), (1,8,16), (1,16,32), (4,8,16), (8,16,32), (16,32,64). Three models of the next kind, fitted by iterative proportional fitting on the table of four:

* **sum:** a term for each of the three past signs with the next (what a linear reading of a superposed field can say);
* **pairs:** a term for each two of the three with the next, and no term of all three with it;
* **all:** the table of the three together, backed off to *pairs* with a strength chosen on the third stretch.

Reported: what the three tell; the part a sum cannot tell (sum minus all); the part that needs all three (pairs minus all); standard errors.

English characters are not measured again: the frozen measurement already has every one of the 63 commonest characters as its own kind.

## Predictions, fixed now

1. **The bridge holds.** T64 on the longer stretch: at every pair up to (6,8) the part that needs both is between 15% and 60% of what the two tell; at every pair from (16,24) on it is under 3%.
2. **Near signs interact at the finer grain.** T256: at every pair up to (6,8) the part that needs both is at least 20% of what the two tell.
3. **Far signs add at the finer grain, by place.** T256: at every pair from (16,24) on the part that needs both is under 5% of what the two tell and under 0.005 bits per sign.
4. **And by topic.** P256: the same two bounds at every pair from (16,24) on.
5. **The floor.** With the farther sign permuted, the part reported as needing both is within 0.001 bits of zero at every pair and grain.
6. **Three near signs need all three; three far signs do not.** At 32 kinds by place, the part that needs all three is at least 10% of what the three tell at (1,2,3), and under 3% at (1,16,32), (8,16,32) and (16,32,64). By topic, under 3% at the same three far triples.

## Decision

* **"Far signs add" stands at 256 kinds** if predictions 3, 4 and 5 hold. If 3 or 4 fails, the article says at which distances an interaction remains at the finer grain, the sentence that keeps or attention over far signs should not pay is withdrawn, and the next learner at scale is given a far part that can hold it.
* **"A sum is enough for far signs" extends to three signs at 32 kinds** if the far part of prediction 6 holds; otherwise the article reports the three-sign term.
* Whatever the outcome, the article's figure is redrawn from this registered measurement with its floor, and the frozen development measurement stays in the supplement as it was.

## Resources

One process on one thread at the lowest priority beside E71; at most 5 GB of memory and 8 hours of wall clock. Every pair and triple is saved as it finishes; the script resumes from what is saved and refuses to run once its result is frozen.

## What this is not

It is still a measurement over kinds, not over the 6,400 tokens themselves: at 256 kinds a table of two past signs and the next has 17 million cells, and one over single tokens would have 2.6 × 10^11. It predicts the kind of the next sign, not the sign. The comparison with a trained network in the article (tokens of a passage that return in a new place) finds an interaction at the grain of the single token that no measurement over kinds can see; this test does not remove that. It measures the text, not a learner.
