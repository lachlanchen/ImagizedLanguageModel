# E81c: how small an interaction could E81's estimator have seen? (registered protocol)

Registered 3 December 2026, after E81's pair measurements by place had been seen in its log (T64 and T256; the topic grain and the three-sign part were still running) and before any planted stream was made.

## Observed limit

In [E81](interactions_finer_grain_protocol.md) the part of what two far signs tell that needs both is reported as exactly zero at several far pairs, with the farther sign in its place as much as with it permuted. The estimator reports zero whenever the development stretch prefers the plain sum to every backed-off table. That is the right answer when nothing is there, and it is also the answer when something is there that 2^28 signs cannot teach a table of 236 × 236 × 236 cells. The registered floor (a permuted sign) says the estimator does not invent an interaction; it does not say how small an interaction it would find. A reader of the article needs that number to know what "none found" excludes.

## The one change

An interaction of known size is planted in the text and the same estimator is run. Nothing of E81 is changed or rerun.

* Pair: the nearer sign 32 back, the farther 48 back (E81 reports zero there at both grains by place).
* Planting: at a random share ε of positions (seed 1), the kind of the next sign is replaced by g(x, z), where x and z are the kinds 32 and 48 back and g is one fixed random map from pairs of kinds to kinds (seed 2). This is an interaction spread evenly over all pairs of kinds, with nothing shared between one pair and another: the hardest kind for a table to learn, so the calibration is of the worst case.
* Grains: T64 and T256 of E81 (kinds by place at six and at eight turns), the same stretches (2^28 to fit, 2^22 to choose the back-off, 2^22 to score).
* ε: 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05.

For each ε: the **planted size** is the loss of the best sum fitted to the planted text minus the loss of the oracle (1 − ε) · sum₀ + ε · [y = g(x, z)], where sum₀ is the sum fitted to the text as it is; both scored on the planted test stretch. (If the text has an interaction of its own at this pair the oracle is not the truth and the planted size is understated, which makes the calibration conservative.) The **reported size** is E81's `needs_both` on the planted text. The **detection level** of a grain is the smallest planted size from which the reported size is at least half the planted one at this and every larger ε.

## Predictions, fixed now

From the count of signs a context has (2^28 over 236² contexts is about 4,800; over 62² about 70,000) and the strongest back-off the estimator may choose (16,384):

1. **At 64 kinds the estimator is sharp:** its detection level is under 0.002 bits a sign.
2. **At 256 kinds it is blunt at the registered bound:** its detection level lies between 0.002 and 0.02 bits a sign; a planted interaction under 0.002 bits is reported at less than half its size.
3. **It never over-reports:** at every ε and grain the reported size is at most the planted size plus 0.001 bits.

## Decision

The article states, beside "none found" at far pairs, the detection level measured here for each grain, as the size of an evenly spread interaction that the measurement would have missed. If prediction 2 holds the article says that at 256 kinds an evenly spread interaction of the size of the registered bound could not have been excluded, and rests the far-signs-add statement at that grain on what was measured (the interactions found at 16 to 32 signs, which are concentrated in common contexts and far smaller) and on the 64-kind grain where the estimator is sharp.

## Resources

One thread at the lowest priority beside E71 and E80b; fourteen runs of one pair; under 2 GB and one hour.
