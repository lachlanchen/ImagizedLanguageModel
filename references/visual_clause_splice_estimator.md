# Writing two clauses from pictured spans

The writer reads an ordered tuple of aligned native word bitmaps. A plan consists of four zero-based addresses in the order `(cut, resume, start, end)`. For a source of length n the legal range is 1 ≤ cut ≤ resume < n and 0 ≤ start ≤ end ≤ resume. It emits the following two tuples.

1. `words[:cut] + (period,)`
2. `words[start:end] + words[resume:]`

The supplied native full stop is the only stored writing literal. Every first clause receives exactly one appended full stop, including a prefix that already ends in punctuation. The second clause retains the last source image, whatever its shape. There is no punctuation filter, case conversion or final punctuation insertion. A zero-width gap at the cut and an empty copied opening are both legal. The copy-disabled control uses the same plan and emits only the suffix in the second clause. The training cohort and comparisons are fixed by the [splice protocol](visual_clause_splice_protocol.md).

## Exact supervision

Compare native bytes, including case and punctuation. The first target must consist of a nonempty source prefix followed by the supplied full stop. Its length determines the cut. Find the length L of the longest exact common suffix of source and second target. The earliest possible resume is max(cut, n − L). Require a nonempty retained suffix. If the second target has length m, the opening at this resume has length k = m − (n − resume). Reject m > n. Use (0, 0) for k = 0. Otherwise choose the leftmost exact occurrence of those first k target images whose exclusive end is at most resume. Failure here excludes every later resume too. Moving resume one word later increases the necessary opening length by one while its latest legal start, resume − k = n − m, stays fixed. Thus this rule picks the shortest exact opening and then the leftmost occurrence. A revision outside the grammar has no training plan and still counts in the admitted denominator.

Consume the supplied stream in order once. Record the numbers seen, aligned and aligned with a nonempty opening. Only aligned sources contribute optical statistics or decision labels. Retain each such source as integer word addresses with four alignment indices. Discard target images after alignment. Sample identifiers record no feature. Save no training page or target with the model.

## Optical features

Use SHA-256 identities for each whole word, its final two native cells and its final cell. A shorter word supplies all its available cells. Count each occurrence in each aligned page once as an exposure. Learn twelve rates, each with exposure count as denominator. In order, their numerators count a position at cut, at cut − 1, in the skipped interval [cut, resume), at resume, at resume − 1, at resume with a nonempty opening, at start of a nonempty opening, at end − 1 of that opening, inside it, at its exclusive end, at resume with an empty opening, and immediately before a nonempty opening's start when that preceding position exists.

Assign a source to a fold by the first byte of SHA-256 of its concatenated whole-word digests modulo four. At fitting and reading use the counts from the other three folds. Smooth each rate from the pooled value through the last cell, two-cell ending and whole word with strengths 16, 12 and 8 respectively. An empty pool gives zeros and an unknown identity inherits its coarser rate. Retain the 48 most frequent whole-word and two-cell identities across aligned training exposures as separate categorical features. Break frequency ties by digest. Use category zero for other ink and one for a missing position. This uses the [argument reader's optical representation](optical_event_argument_estimator.md).

For a candidate boundary j include page length, j, n − 1 − j and j/(n − 1). At offsets −2 through +2 include all twelve rates and whole-word categories. Include two-cell categories immediately before and at j. Also include all rates and the whole-word category of the first page word. For each conditioning address a, include its index, j − a, the magnitude and sign of that offset, all rates at a, and whole-word categories at a − 1 and a. Include the means of rates 3, 4, 7, 8 and 9 strictly between a and j. Empty intervals and missing locations supply zero rates. Each decision receives the same candidate features with its own ordered conditioning addresses.

## Learned decisions and decoding

Fit five binary logistic histogram-boosted tree ensembles, in the order below. During training, conditioning addresses come from the exact alignment. During writing, each comes from an earlier decision on the same source.

| Head | Candidates | Conditioning addresses | Training pages |
| --- | --- | --- | --- |
| Cut | 1 through n − 1 | None | All aligned |
| Resume | cut through n − 1 | cut | All aligned |
| Copy | Score resume once for a nonempty opening | cut | All aligned |
| Start | 0 through resume − 1 | cut, resume | Nonempty openings |
| End | start + 1 through resume | cut, resume, start | Nonempty openings |

For each pointer keep its aligned candidate and uniformly sample up to four other legal positions without replacement. Keep negatives in order when four or fewer exist. Assign sampled negatives the inverse inclusion probability and positives unit weight. Use a fresh NumPy PCG64 generator per head seeded with 20261203 plus its zero-based head index. The copy gate uses one unit-weight observation per aligned page at the original prevalence. Every head uses scikit-learn's HistGradientBoostingClassifier with log loss, 70 iterations, learning rate 0.10, 15 leaves, minimum 10 examples per leaf, L2 penalty 1, 64 bins, early stopping disabled and its head seed. Mark image identity columns categorical.

At each pointer score every legal position and choose the highest logit, breaking ties toward the smaller address. Copy only for a strictly positive gate logit (probability above one half). Otherwise emit the canonical empty opening. A constant pointer ties all positions. A one-class gate chooses its observed action. With no reachable training page the fit raises an error. This decoder uses no reference, input annotation, external model or manually identified linking word.

Fit the heads serially with one native thread and build one head's sampled matrix at a time. At most five candidate rows per eligible page enter a pointer fit. The fit budget is one CPU core, 4 GiB RSS and twenty minutes. Save the period bytes, four optical tables, fitted heads and coverage counts by atomic replacement of a trusted local model file. Synthetic checks cover exact alignment under repeated images, closure, learned addresses, copy ablation and restoration.
