# Estimating a governing subject from native word ink

For each marked predicate, the router assigns probability to every other word on the page as its subject donor and to a final direct choice. When it selects a donor, it also predicts which role to read at the donor and which role to replace at the child. The frozen argument reader supplies the actual role distributions. The input to each decision is the ordered sequence of native word bitmaps and the one marked position. Training labels and evaluation criteria follow the [governing-subject protocol](learned_governing_subject_protocol.md).

## Training measurements

Use one exposure per word occurrence per supplied predicate row. Hash the complete word, its last two cells (the whole word if shorter), and its final cell, as in the [argument estimator](optical_event_argument_estimator.md). In exposure order estimate the following twelve event frequencies per image.

1. The word is the marked predicate.
2. It is a routed child.
3. It is the labelled donor.
4. It immediately precedes a routed child.
5. It lies strictly between the two endpoints of a real route.
6. It immediately precedes a direct predicate.
7. It is one of the three words immediately to the left of a direct predicate.
8. It immediately precedes a donor.
9. It is one of the three words immediately to the left of a donor.
10. It is a route endpoint whose subject occupies the patient role.
11. It immediately precedes such a patient endpoint.
12. It immediately precedes a route endpoint whose subject occupies the actor role.

Each rate has the same denominator. Missing role labels contribute only to the role-independent counts. Smooth toward the pooled exposure rate, then through the last cell, last two cells and whole image, with pseudocount strengths 16, 12 and 8. An empty pool gives zero rates. Assign each page to one of four folds by the first byte of SHA-256 of its concatenated whole-word digests modulo four. For both fitting and inference, compute every supervised rate from the other three folds. Save all four sets of smoothed tables and select one by the same pictured-page hash on each call. This uses a single table lookup per word and a single evaluation of each head per decision. In each of the whole-word and two-cell vocabularies retain the 48 identities with the most exposures as categorical features, breaking ties by digest. Other ink has category zero. An out-of-page position has category one and zero rates.

## Route decision

Fit a binary gate on all events. Its geometry consists of page length, child index and number of following words. Its optical features include all twelve rates and the whole-word category at offsets −3 through +2 from the child, and the two-cell category at the child. Take the maximum of rates 1 and 3 separately on each side of the child. Use zero for every empty interval summary.

To distinguish a linking word from intervening content, consider the preceding twelve positions. Select the position with greatest rate 4 divided by (rate 4 + rate 6 + 0.001), breaking ties toward the child. Include its distance, whole-word category and twelve rates, the whole-word category immediately after it if strictly before the child, and the sum and maximum of rates 1, 3, 4, 6, 7 and 9 strictly between it and the child. If the cue is missing use zero distance and the missing-position features. The local categories and left-context rates can capture an overt nominal prefix from ink even though training supplies no nominal tags.

## Donor and role decisions

Train a binary donor scorer only on real routes. The child is the anchor and each other position is a possible endpoint. Keep the labelled donor and up to twelve uniformly sampled other eligible positions without replacement. Use NumPy PCG64 seeded with 20261203 in supplied row order, retaining all negatives in order when twelve or fewer exist. Give each sampled negative its inverse inclusion probability and the donor unit weight. At reading time score all eligible positions, on either side.

Pair geometry comprises page length, both indices (anchor then endpoint), number of words after each, and the signed endpoint-minus-anchor offset, its magnitude and sign. At both indices include the twelve rates and whole-word category at offsets −2 through +2 and the two-cell category at the index itself. Take sums and maxima of rates 1, 3, 4, 6, 7 and 9 strictly between the two indices. At the endpoint also take the maxima of those six rates over the four immediately preceding words. These measurements describe intervening link ink, competing predicate shapes and the prefix of a possible governing verb.

Train one shared binary voice classifier for the probability that a subject occupies the patient role. Each real route supplies one example per observed role. Use the same pair features, centring the endpoint on the word whose voice is being read, and append a binary indicator for the child endpoint. Each observed role has unit weight. At reading time apply this classifier in both orientations to the selected pair. Predict patient for a probability strictly above one half and actor otherwise.

## Fit, probability and storage

Use scikit-learn histogram gradient boosting with logistic loss, 90 iterations, learning rate 0.10, at most 15 leaves per tree, minimum 10 samples per leaf, L2 penalty 1, 64 bins, early stopping disabled and seed 20261203 for all three heads. Treat the image identity columns as categorical. For the gate give each class total weight equal to half the number of events. Add the log of the original training routed-to-direct count ratio to the resulting gate logit at inference. This corrects the imposed class prior. Empirical probability calibration remains to be measured. A one-class gate returns its exact observed probability. A single-class voice head returns the observed role, and an entirely unlabelled voice head defaults to actor. Constant or absent donor logits yield a uniform conditional choice.

Let the corrected gate probability be g. Assign the direct choice mass 1 − g, the marked word zero, and the other words g times the softmax of their donor logits. A single-word page always assigns unit mass to direct. Select the largest mass, breaking ties in page order with direct last. Direct selection returns no donor or roles. This fixes the decision threshold before evaluation and accounts for uncertainty between competing donors.

The matched geometry arm uses the same events, sampling, heads, weights and decision rule. Its inputs are the geometry columns and the voice head's endpoint indicator. It learns no optical tables. Fit the heads serially with one native thread, retaining compact word indices for training and at most thirteen donor candidates per real route. Save the arm, optical measurements and fitted heads together by atomic file replacement. The protocol limits fitting to one CPU core, 4 GiB and twenty minutes. Constructed images suffice for implementation and restoration checks. The supervised corpus fit and evaluation are separate operations.

## Synthetic fold-scale check and amendment

The initial registration used fold-excluded tables to fit the heads and full training counts to read new pages. In a constructed check, a connector followed by an overt nominal prefix should lead to direct reading. The first gate tree split at 0.00007814 on the summed predicate rate strictly between the cue and the child. On the nominal-prefix pages this sum ranged from 0.00011 to 0.00018 with fold-excluded tables. The full table reduced the smoothed sum to 0.00006073. All eight nominal-prefix decisions switched to routing. The eight ordinary-content decisions and eight genuine routes, including both voices, were correct.

Replacing only the inference tables with the table for each page's own hash fold recovered all eight nominal-prefix decisions and preserved the other sixteen. The amended estimator therefore uses the same fold assignment and smoothing sample at both stages. Each query draws supervised optical counts from approximately three quarters of the training pages. The heads still fit every training event. This amendment precedes corpus fitting and scoring. The gate prior, labels, feature definitions, heads and decision thresholds retain their registered values.
