# E19: reading an old script with shape and context together (result)

**Combined by Bayes' rule, shape and context read 22.1 % of the characters of a seal-script page and 20.0 % of a clerical page. Each source alone reads about 3 %. The page is still read 3.31 bits per character worse than its modern form, so the 1-bit bar is missed again.**

[Protocol, registered after E17 and before any code](contextual_reading_protocol.md) · evidence: [`result.json`](evidence/e19_contextual_reading/result.json) · code: [`scripts/e19_contextual_reading.py`](../scripts/e19_contextual_reading.py) · theorems: `shape_and_context_ge_shape`, `reading_stays_below` in `Decoding.lean`

Nothing was trained. The recogniser is E17's; the prior is the frozen E14 count system; one number, β, was chosen on development text (2 for seal, 1 for clerical).

## Endpoint 1: share of re-rendered characters read correctly

| Reader | Seal page | Clerical page |
|---|---:|---:|
| Shape alone (E17) | 3.2 % | 4.4 % |
| Context alone | 2.9 % | 4.6 % |
| **Shape and context** | 22.1 % | 20.0 % |
| Shape and context, true earlier text | 43.9 % | 49.5 % |

| Paired difference | Seal | Clerical |
|---|---|---|
| Shape and context − shape alone | +18.9 pts [+17.7, +20.5] | +15.6 pts [+14.3, +17.2] |
| Shape and context − context alone | +19.2 pts [+18.3, +20.3] | +15.4 pts [+14.4, +16.2] |

**Registered decision: context reads what shape alone cannot: yes.**

## Endpoint 2: the frozen memory scoring the page as read

| Reader | Seal: bits per character | above the modern page (5.860) | Clerical: bits | above modern |
|---|---:|---|---:|---:|
| Shape alone | 9.313 | +3.45 [3.02, 3.81] | 9.048 | +3.19 |
| Context alone | 11.458 | +5.60 [5.08, 6.07] | 10.748 | +4.89 |
| **Shape and context** | 9.173 | +3.31 [2.94, 3.66] | 9.348 | +3.49 |

**Registered decision: a modern memory reads a seal page within 1 bit: no.**

## Reading

* Neither source can read alone. The recogniser's first choice is right for about one character in thirty. The memory, predicting from its own guesses with no image, has nothing to hold on to and is right as rarely.
* Together they are worth about seven times either. The memory narrows the candidates to a few dozen, and among those the recogniser's weak evidence is often enough.
* With the true earlier text as context the reader is right about twice as often. About half of the errors that remain are therefore the reader's own mistakes fed back as context. Accuracy in and accuracy out are tied by a monotone map, and the reader settles at its fixed point.
* The recogniser is the limit. Even with perfect context it is right less than half the time, so a better page reading needs a better channel: more images per character, the 64-pixel store in place of 32-pixel cells, and training on signs in running inscriptions.

## Run record

* Reading is greedy and sequential; windows are decoded in parallel and the pass is repeated until the symbol carried into each window stops changing, for at most four passes. Carried symbols still changing at the last pass: seal 1, clerical 3 of 4,096.
* β was chosen on the first 65,536 development targets, a prefix of the development stream, to stay inside the time budget.
* The first run was lost to a machine restart after the seal page's development settings had finished. Those five accuracies were kept from its log, rounded to four decimals; everything else was recomputed. The dense prior reproduces E14's frozen target bits to 2e-06 bits.
