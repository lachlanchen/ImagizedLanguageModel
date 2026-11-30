# E19: reading an old script with shape and context together (registered protocol)

Registered 30 November 2026, after E17's result and before any code for this test was written.

## Observed failure

In [E17](cross_era_result.md) the cross-era recogniser decided every character alone. It read 3 % of the tokens of a seal-script page correctly, and the modern-language memory then scored the page 3.45 bits per character worse than the modern page. The registered bar was 1 bit.

## One change

The recogniser's evidence and the memory's prediction are combined by Bayes' rule. Nothing is retrained.

For the character at position *t*, with image *x* and the characters already read *h*:

    score(c) = β · s(x, c) / τ + log p(c | h)

* *s(x, c)* is the cosine similarity between the image and the modern printed form of *c*, from the E17 encoder that did not train on that character; τ = 0.07 is the temperature the encoders were trained with.
* *p(c | h)* is the frozen [E14](counts_cache_induction_result.md) count system over all 22,298 characters, with its fitted weights.
* *h* is the reader's own earlier output, not the truth: reading is sequential and greedy, and errors propagate.
* β is one number, chosen from {0.25, 0.5, 1, 2, 4} on the development stream re-rendered in the same way, for token accuracy. It is the only fitted quantity.

Characters with no historical image are shown in modern form and are read exactly, as in E17.

## Readers compared

1. **Shape alone** (E17): argmax of *s(x, c)*.
2. **Context alone:** argmax of *p(c | h)*, with the image ignored.
3. **Shape and context** (the change): argmax of the score above.
4. **Shape and context with the true history** in place of the reader's own: an upper bound on what error propagation costs.

## Endpoints

On the 262,144 test targets, for the seal page and the clerical page:
1. Token accuracy on re-rendered tokens for each reader, and the paired difference of reader 3 over reader 1 and over reader 2, with the article bootstrap.
2. Bits per character of the frozen count system reading reader 3's output, minus the modern page's 5.860.

## Decision

* **Context reads what shape alone cannot** if reader 3's accuracy exceeds both reader 1's and reader 2's, with lower bounds above 0, on the seal page and on the clerical page.
* **A modern memory reads a seal page** if endpoint 2 for seal is below 1 bit, the bar registered for E17.
* Each can fail by itself. There is no other reader, no retuning on test and no rerun.

## Resources

CPU only, at most 2 threads, 9 GB of memory and 60 minutes. The dense distribution is computed one position at a time (4,096 windows × 22,298 characters), never for the whole test at once.
