# E60: a trained network and a memory written in one pass, on new material (registered protocol)

Registered 1 December 2026, before the part of the test text named below was scored by the network or by the memory in MiniMind's tokens, and before the test script was written.

## Why

The first-principles note ([first_principles_of_efficient_language_learning.md](first_principles_of_efficient_language_learning.md)) separates two kinds of regularity: facts, which a memory written once holds cheaply, and structure, which needs a learner that generalises. If that separation is real, a network trained elsewhere and a memory written over new material should each have what the other lacks, and joining them should beat both with no training step. In development it did.

## What is joined

* **The network:** MiniMind2-Small (26 million parameters), the weights its authors released, unchanged. It was not trained on Chinese Wikipedia.
* **The memory:** the count system of this project (counts of orders one to four, cache, induction, copy memory; `ilm.reader.Reader.build`) over the 2²³ training characters of Chinese Wikipedia in MiniMind's own tokens. Written once; its CPU-seconds are recorded.
* **Joined token by token**, both being models of the same row of tokens:
  1. one share for the memory, fitted on development text;
  2. a share for each context cell (how many tokens of history the memory has met, the class of its longest copy, five levels of the network's highest probability), each fitted on development text, cells with fewer than 50 development tokens taking the one share;
  3. a share that follows success: after each token the memory's share is multiplied by its probability of that token to the power 0.25 against the network's, renormalised, and a tenth of it is moved toward the other route; it starts at one half at the start of the text.

## Development (disclosed; not evidence)

On the first 65,536 characters of the test text (now development material): network 6.051 bits per character, memory 5.476, one share 4.881, shares by context 4.824. The following share, with its two settings chosen on the first half of those tokens and scored on the second half: 4.511 against 4.617 for one share. Taking the better of the two at each token, which is not a model: 4.18. The memory took 64 CPU-seconds to write.

## Material

* Training text for the memory: the first 2²³ characters of the Chinese Wikipedia training text.
* Development text, for the shares: the first 65,536 characters of the development text.
* **Test text:** characters 65,536 to 262,144 of the test text (196,608 characters). Not used in development.
* Bits per character: total bits over the tokens scored by both, divided by the characters those tokens spell. Intervals: 95% bootstrap over windows of 512 tokens of the paired difference.

## Predictions, fixed now

1. **Complementary:** one share is at least 0.8 bits per character below the network alone and at least 0.3 below the memory alone, with both intervals below zero.
2. **Context helps:** shares by context are at least 0.02 below one share, interval below zero.
3. **Following success helps:** the following share is at least 0.05 below one share, interval below zero.
4. **Headroom remains:** the better of the two at each token is at least 0.4 below the best of the three joins.

## Decision

* **A trained network and a memory written in one pass are complementary on new material** if prediction 1 holds.

## What this is not

No training step is taken, so nothing here measures the cost of training. The network was trained by its authors on other text with a GPU; the claim is only about what a minute of counting adds to it on material it has not seen, and what it adds to the counting. The released weights are tuned for conversation and are scored on plain text.

## Resources

CPU only, one process of 2 threads, under 6 GB. MiniMind's weights and tokenizer are fetched from Hugging Face (`jingyaogong/MiniMind2-Small`, Apache-2.0) and are not committed.
