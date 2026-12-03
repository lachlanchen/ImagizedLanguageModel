# E83: what the order of two past signs tells, by distance (registered protocol)

Registered 3 December 2026, before any code for it was written. Nothing of this quantity has been looked at on any stretch.

## Observed limit

The learner's far part keeps a sum of images, and a sum does not know the order of what was added. [E81](interactions_finer_grain_result.md) measured what a *linear reading* of such a sum misses of what two far signs tell (the part that needs both). It did not measure what the *sum itself* misses, whatever the reading: the order of the signs. The two are different questions, and a theorem now separates them (`IlmTheory.Bag.exists_reading_of_image`): if the weight of a past does not depend on the order of its signs, the prediction of the next sign depends on the past only through its superposed image, so everything a linear reading misses is still in the image; and where order matters no reading of the image recovers it (`alternating_not_reading_of_image`). Whether far signs are exchangeable in that sense is a property of the text, and it has not been measured.

## The one change

One measurement of the text with the tables of E81; no learner is trained or changed.

* **Stream, kinds, fit and back-off stretches:** as E81 (MiniMind's tokens; 2^28 tokens to fit, the next 2^22 to choose back-off strengths). Two grains: kinds by place and kinds by topic at eight turns of the tree (236 and 247 kinds).
* **Score:** tokens 285,212,672 to 289,406,976 (2^22), which nothing has read: not E81's test stretch, not the stretch of the development look, not E82's.
* **Pairs** of distances back (i, j): (1, 2), (2, 3), (4, 6), (8, 12), (16, 24), (24, 32), (32, 48), (48, 64).
* **Two models of the kind of the next sign given the kinds x at i and z at j:**
  * *in order:* E81's table of the two signs, backed off to the best sum of a term for the sign at i and a term for the sign at j, the strength chosen among E81's nine and the sum itself;
  * *as a bag:* the same with the two places made indistinguishable: the table counted on {x, z} whichever stood where (the counts of (x, z) and (z, x) added), backed off to the best sum in which a sign has the same term at either place, the strength chosen in the same way.
* **What order tells:** the loss of the bag model minus the loss of the model in order, on the score stretch, in bits a sign and as a share of what the two signs tell in order (the loss with neither sign minus the loss in order). Standard errors over the 64 blocks of 2^16 positions. Reported beside it: the same difference between the two sums alone (what the place of a sign tells when signs only add).

## Predictions, fixed now

1. **Near, order tells much:** at (1, 2) at least 20% of what the two signs tell, at both grains.
2. **It falls with distance:** at both grains the share at (1, 2) is above the share at (4, 6), which is above the share at (16, 24).
3. **Far, by place, order tells nothing measurable:** from (16, 24) on, under 1% of what the two tell and under 0.001 bits a sign.
4. **Far, by topic, order tells little:** from (16, 24) on, under 2% of what the two tell and under 0.005 bits a sign.

## Decision

* If predictions 3 and 4 hold, the article states that from sixteen signs back two signs tell as a bag what they tell in order, to within the shares measured, and therefore that the superposed image is a sufficient record of far signs to that precision: what a linear reading of it misses (E81) is a matter of how the image is read, not of what it keeps.
* If either fails, the article states the distances and sizes at which order still tells, the statement of sufficiency is not made beyond them, and the learner's several fading rates (which keep how long ago, not which first) are named as its only record of far order.
* Every prediction is reported, held or failed. The estimate can be negative (the bag model pools the two orders and has twice the counts in a cell); negative values are reported as they are.

## Limits registered

Two signs; kinds, not tokens; one text. Order here includes distance: the sign at i is nearer than the sign at j, and a bag forgets that as well. A measurement over kinds cannot show that two particular words far apart mean the same in either order.

## Resources

One thread at the lowest priority; sixteen pairs of tables of at most 247^3 cells; under 3 GB and two hours.
