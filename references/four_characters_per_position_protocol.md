# E63: four characters per position (registered protocol)

Registered 1 December 2026, before the code was written.

## Why

The cost of training a network, per character of text, is the number of positions per character times the cost of a position times the number of passes ([first principles](first_principles_of_efficient_language_learning.md), section 1). A network that reads a patch of several glyphs at each position has fewer positions per character. In [E12c](visual_chunking_result.md) a reader of two characters per position scored 8.786 bits per character against 8.985 for the reader of one, at half the positions. This test asks whether the saving goes on: four characters per position, a quarter of the positions.

## The one change

The network of E12c with patches of four glyphs (`ChunkBodyK`, k = 4): a position reads a 32×128 image of four characters through the same two convolutions and one linear map; the body (four layers, width 128, as before) runs over 16 positions for 64 characters; the next four characters are spelled in turn from the position's state, each after the first with the tied images of those already spelled added through its own linear map and normalisation. Same training text (2²³ characters of Chinese Wikipedia), same number of updates (4,096), batch, learning rate, seed and test targets as E12c, so every model scores the same characters. The run checkpoints every 200 updates.

## Predictions, fixed now

1. **Quality is nearly kept:** bits per character on the test targets are at most 0.3 above the one-character reader G on the same targets (8.985), with a quarter of the body positions per character.
2. **A predicted cost against two characters:** worse than the two-character reader (8.786), because three of every four characters are spelled by a small local part and not by the body.
3. **Cheaper to train:** fewer CPU-seconds per update than the two-character reader took (4.34 seconds per update, on a machine shared with other jobs; reported with that caveat).

## Decision

* **A four-character visual unit costs a quarter of the body positions at nearly matched quality** if prediction 1 holds.
* If it fails, the saving from larger units stops at two characters for a network of this size, and that is the finding.

## What this is not

Both readers are small networks after one pass, far from the count system (5.86 bits at the same text). The test compares units, not the network against counting. Timing on a shared four-core machine is indicative only.

## Resources

CPU only, three threads, under 2 GB, about three to five hours.
