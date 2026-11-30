# E21: can the order of the scripts in time be read from their shapes? (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Question

If each stage of the script was copied from the one before it, the stages form a chain, and information can only be lost along a chain. Shapes two steps apart should then be less alike than shapes one step apart, and the true order should be recoverable from pairwise likeness alone, without any dates.

Theorem behind the test (`Chronology.lean`): for a similarity that decreases along a chain, the two least similar stages are the two ends, and sorting by similarity to an end recovers the order.

## Data

* **Glyphs:** the EVOBC images of the six historical stages as 32×32 cells (the cells of E17), and the modern printed cell of each character as a seventh stage.
* **Characters:** the 522 characters attested in all six historical stages, with a modern cell.
* **Reference order** (conventional dates): oracle bone, bronze, Spring and Autumn, Warring States, seal, clerical, modern print.

## Measure

* Each cell is blurred with a 3×3 box and scaled to unit length.
* For a character and two stages *a*, *b*: the mean, over the images of *a*, of the highest cosine similarity to any image of *b*, averaged with the same from *b* to *a*.
* **Stage similarity** *S(a, b)*: the mean of that over the 522 characters.

A second, pre-specified measure uses the E17 encoders' embeddings in place of blurred pixels, each character embedded by the encoder that did not train on it. The pixel measure is primary because the encoders were trained to pull every stage towards the modern form.

## Endpoints

1. The 7×7 similarity matrix.
2. **Seriation:** for each of the 2,520 orders (reversals identified), the number of violated chain inequalities *S(i, k) ≤ min(S(i, j), S(j, k))* for *i < j < k*. The rank of the reference order among all orders, and the best order.
3. **Bootstrap** over characters (2,000 resamples): how often the reference order has the fewest violations, and how often each adjacent pair of the reference order is adjacent in the best order.
4. The same for the six historical stages alone (360 orders).

## Decision

* **Chronology is recoverable from shape** if the reference order has the fewest violations of all 2,520 orders (ties counted against it) and does so in at least 95 % of bootstrap resamples.
* **Partly recoverable** if it is within the best 1 % of orders (rank ≤ 25).
* Otherwise the stages do not form a chain in these images; report the best order and where the reference order breaks.

## Caveat registered in advance

The historical record is not a single chain. Small seal descends from the western (Qin) line of Zhou script, in parallel with the eastern Warring States scripts, and clerical descends from Qin writing. A break between Warring States and seal would therefore be informative, not a defect of the method. Stage labels also differ in medium (knife on bone, cast bronze, brush), which affects shape independently of time.

## Resources

CPU only, one thread, under 10 minutes. No learning.
