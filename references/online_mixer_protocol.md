# E62: one online unit that learns when to trust the memory against the network (registered protocol)

Registered 1 December 2026, before the text named below was scored by the network or the memory, and before the test script was written.

## Observed

In [E60](network_plus_memory_result.md) a trained network and a one-pass memory joined by one fixed share read new text 0.73 and 0.89 bits per character better than either alone; choosing the better of the two at each token would have gained a further 0.6. The join's share was fitted beforehand on other text and then held fixed, or followed a fixed rule.

## The one change

A single unit that learns while it reads (`scripts/dev_online_mixer.py`, function `unit`). Before each token it has: the context cell of E60 (how much history the memory has met, the class of its longest copy, five levels of the network's highest probability) and two running averages, one fast (rate 0.3) and one slow (rate 0.03), of the log of the memory's probability over the network's on the tokens just read. The memory's share is the logistic function of a weight for the cell plus a bias plus a weight times each average. After the token is seen, each of those weights moves by 0.02 times the slope of the log of the joined probability. All weights start at zero, so the share starts at one half. Nothing is fitted on other text. One pass.

## Development (disclosed; not evidence)

On E60's test text (characters 65,536 to 262,144 of the test text): one share 5.230 bits per character, shares by context 5.210, the following share 5.173, the unit 5.157 (5.159 and 5.164 with steps of 0.05 and 0.1; 5.191 with the cells alone, 5.163 with the averages alone). Network 5.959, memory 6.124, the better of the two at each token 4.571.

## Material

The network (MiniMind2-Small as released) and the memory (the count system over 2²³ characters of Chinese Wikipedia in MiniMind's tokens) are those of E60. **Test text:** characters 65,536 to 262,144 of the Chinese development text, which neither has scored (its first 65,536 characters were used to fit E60's shares). The one share (0.404) and the shares by context are E60's, fitted there. Bits per character as in E60; intervals by bootstrap over windows of 512 tokens.

## Predictions, fixed now

1. **The unit beats a fixed share:** at least 0.04 bits per character below one share, interval below zero.
2. **It beats the following share:** below it, interval below zero.
3. **Both kinds of evidence count:** the unit with cells and averages is below the unit with either alone.
4. **Headroom remains:** the better of the two at each token is still at least 0.4 below the unit.

## Decision

* **A unit that learns while it reads is the better way to join a network and a memory** if predictions 1 and 2 hold.

## What this is not

A way to make either part better. The unit has two dozen weights and a table of at most a few hundred; it only decides whom to trust.

## Resources

CPU only, one process, under 6 GB.
