# Estimating argument positions from word images

The reader takes an ordered sequence of aligned word images and the index of a marked predicate. It returns one distribution each for the actor and undergoer over every word position and an additional position for absence. Both distributions may select absence. Labels have the operational dependency-based meanings in the [experiment protocol](optical_event_arguments_protocol.md).

## Optical measurements

Each word is a nonempty sequence of native 32 × 32 byte cells with ink in each cell, as in the [grounded ink representation](../ilm/visual_lm/ink_spelling.py). Index the complete word, final cell and final two cells by SHA-256 of the corresponding bytes. A one-cell word supplies that same cell to the two-cell table. Learn all counts from the supplied training rows. Each predicate row contributes one exposure for each token occurrence, including repetitions. The reader requires neither a character decoder nor a syntactic annotation at prediction.

Estimate twelve rates per word image. Each counts the following event at the exposed position, in the order listed.

1. The position is the marked predicate.
2. It is the actor to the left of the predicate.
3. It is the actor to the right.
4. It is the undergoer to the left.
5. It is the undergoer to the right.
6. It immediately precedes the marked predicate.
7. It immediately precedes a predicate with a left undergoer and a right or absent actor.
8. It immediately precedes a predicate with an actor at least three words to its left.
9. It immediately precedes an expressed right actor.
10. It immediately precedes an expressed right undergoer.
11. It is the predicate and its actor is absent.
12. It is the predicate and its undergoer is absent.

Rate 7 lets auxiliary ink supply evidence about the direction of the two relations. Rate 8 supplies a cue for finding a more distant subject, including one shared by coordinated predicates. Both also count constructions outside those grammatical classes. Neither rate requires a voice or coordination label.

Start with the pooled event frequency (zero for an empty pool). Smooth each finer rate as (event count + strength × coarser rate) / (exposures + strength). Proceed from the pool to the one-cell ending, then the two-cell ending, then the whole word with strengths 16, 12 and 8 respectively. An unseen identity inherits its coarser rate. For training features exclude all rows of the pictured sentence's fold from the rate counts. Use four folds, given by the first byte of SHA-256 of the concatenated whole-word digests modulo four. Use all training counts for prediction. Independently retain categorical identities for the 48 most frequent whole words and 48 most frequent two-cell endings across training exposures. Break frequency ties by digest bytes. Use separate categories for other ink and a missing position.

## Candidate features

Both fits use sentence length, predicate index, number of words after it, absence indicator, candidate index and number of words after the candidate, signed and absolute candidate-minus-predicate offset and its sign. For absence both candidate coordinates are −1 and all three offset features are zero. The geometry control uses only these nine measurements.

The optical fit adds the following columns. A missing word supplies a zero rate vector. Positions beside an absent candidate are also missing.

- Whole-word categories at candidate offsets −1, 0, +1 and predicate offsets −2, −1, 0, +1, +2. Two-cell ending categories at the candidate and predicate.
- All twelve rates at the candidate and predicate. At candidate offsets −1 and +1 and predicate offsets −2, −1 and +1, retain rates 1, 2, 5, 7, 8 and 9.
- For those same six rates, record the sum and maximum strictly between candidate and predicate. Empty intervals and absence give zeros. Record their maxima over each whole side of the predicate for every choice, including absence.
- Find the nearest earlier position whose predicate rate is at least 0.10. Include its presence and its signed offsets from the marked predicate and candidate (earlier position minus each index). Use zero for an undefined offset. These features let a tree relate a candidate to an earlier verb even across an intervening object.

## Fit and reading rule

Fit two separate binary logistic histogram gradient-boosted tree ensembles, one for selection of each relation. In each row retain absence and both distinct expressed labels. Uniformly sample up to five additional positions without replacement from the remaining words, using NumPy's default PCG64 generator seeded with 20261203 in supplied row order. Give each sampled position the inverse of its inclusion probability. Mandatory positions have weight one. Both fits and both relations use the same sampling rule. At prediction score every choice, including the marked word. Apply a numerically stable softmax across all binary decision logits separately for each relation. This defines a conditional score from the binary odds. The empirical calibration of those probabilities is open. The first maximum in page order wins a tie, with absence last.

Use scikit-learn's HistGradientBoostingClassifier with log loss, 80 iterations, learning rate 0.10, at most 15 leaves per tree, minimum 10 sampled choices per leaf, L2 regularization 1, 64 histogram bins, early stopping disabled and seed 20261203. Mark the ten identity columns categorical. Use one native thread and train the relations successively. The one-class degenerate fit uses constant logits. Store integer page indices and digest tables during fitting and bound the sampled feature matrix by eight choices per training row. Save the geometry setting, trained optical tables and both decision functions together by atomic file replacement. Model files are trusted local artifacts.

Implementation checks use constructed ink for subject sharing, passive auxiliaries, expressed and missing arguments, unfamiliar ink, geometry invariance, normalized outputs and restoration. The independent corpus fit has ceilings of one core, 4 GiB and twenty minutes per arm. Its held corpora, reading rule, joint thresholds and actions for either outcome are fixed by the [experiment protocol](optical_event_arguments_protocol.md).
