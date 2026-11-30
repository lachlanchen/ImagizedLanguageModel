# E31: copying from the training text at every length, at scale (registered protocol)

Registered 30 November 2026, after E29 and before any code for this test was written.

## Observed lead

In [E29](corpus_induction_result.md), proposing what followed the longest exact match of the recent text in the training text gained 0.004, 0.017, 0.030, 0.040, 0.064 and 0.099 bits per character at 2¹⁸ … 2²³ training characters. It is the only change so far whose value grows with data. Its hash tables held six lengths and did not fit beyond 2²³ characters.

## One change

The six hash tables are replaced by one **suffix array** of the training text, which answers "how often did this string occur, and what followed it" for every length at once, in about 12 bytes per character of text.

* **Match:** the longest suffix of the recent text, of any length from 4 to 24 characters and inside the target's 64-character window, that occurs in the training text.
* **Proposal:** the characters that followed it there, in proportion to their counts.
* **Mixture:** as in E29, weights by EM on the development stream for each pair (page match 0–3; corpus match none, 4, 5, 6–7, 8–11, 12–15, 16–23, 24). The floor and cache decay of each size's E14 system are fitted on development text as in E22's secondary.

Nothing else changes; no gradient step is taken.

## Prediction, fixed now

* The gain over the E14 system keeps growing: larger at 2²⁴ than at 2²³, at 2²⁵ than at 2²⁴, and at 2²⁶ than at 2²⁵.
* At 2²⁶ characters the gain is at least 0.15 bits, so the system scores at most 5.12 bits per character (the E14 system scored 5.270 there).

## Endpoints

At 2²³, 2²⁴, 2²⁵ and 2²⁶ training characters, on the 262,144 test targets:
1. bits per character of the E14 system and of the system with the suffix-array expert, the paired difference at the largest size (article bootstrap), and the share of targets at each match length;
2. build CPU-seconds and bytes of the suffix array;
3. at 2²³, the difference from E29's hash-table result (a check: all lengths 4–24 against six lengths).

## Decision

* **The lead holds at scale** if both predictions are met.
* **It saturates** if the gain stops growing or the 0.15-bit mark is missed; the report then gives the size at which it flattened.
* If a size does not fit the memory ceiling the test stops there and says so.

## Resources

CPU only, 2 threads, 9 GB, 60 minutes. Each size is saved when finished.
