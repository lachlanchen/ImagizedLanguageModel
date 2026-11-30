# E27: decipherment by expectation–maximization with a shape prior (registered protocol)

Registered 30 November 2026, after E24's seal page had collapsed and before any code for this test was written.

## Observed failure

In E24 every sign was re-decided from the summed evidence of its contexts, computed from the previous reading. On the seal page accuracy fell from 22.1 % to 2.2 %. With most of the earlier text wrong, the summed context evidence of a frequent sign is large and misleading, a single shape term cannot outweigh it, and nothing stops many signs taking the same frequent character.

## One change

Hard decisions are replaced by soft ones, in the standard model for breaking a substitution cipher: a hidden Markov model fitted by expectation–maximization.

* **Hidden state:** the modern character at each position. **Observed:** the sign (a historical image, or the printed character where no historical image exists).
* **Transitions:** the frozen count memory's distribution of a character given the one before it (modified Kneser–Ney, orders one and two). Frozen.
* **Emissions** P(sign | character): re-estimated at every iteration from expected counts, plus one pseudo-count spread over the sign's candidates in proportion to the shape evidence exp(β·s/τ), with E19's β and τ. A character printed on the page in modern form emits that form, so its emission mass is already accounted for and historical signs are steered away from it.
* **Candidates of a sign:** its 32 nearest modern characters by the E17 encoder, filled up to 128 with the most frequent characters of the training text. The share of test tokens whose true character is among its sign's candidates is the method's ceiling and is reported.
* **Iterations:** 8, fixed. Each 64-character window is one sequence.
* **Reading:** after the last iteration every sign takes the candidate with the largest total posterior over its occurrences, so that each sign has one reading.

Nothing is trained by gradient and no label of the test page is used.

## Endpoints

On the seal page and the clerical page:
1. share of re-rendered characters read correctly, with the paired difference from E19's reader (article bootstrap); also the ceiling and the token-level posterior reading;
2. bits per character of the frozen E14 count system on the page as read, minus the modern page's 5.860.

## Decision

* **Soft pooling helps** if accuracy exceeds E19's with a lower bound above 0 on both pages.
* **A modern memory reads a seal page** if endpoint 2 for seal is below 1 bit.
* Each can fail by itself. No other iteration count or candidate count is reported as the result.

## Resources

CPU only, at most 2 threads, 8 GB and 45 minutes. Each iteration's emission table is saved.
