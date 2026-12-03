# E82: what a second reading of the far image tells (registered protocol)

Registered 3 December 2026, before any code for it was written. The development measurement named below had been seen; it reads two signs, and none of the stretches scored here.

## Observed limit

[E81](interactions_finer_grain_result.md) measured two and three far signs. Among them a sum of one term for each sign misses 2 to 3% (two signs) and 5 to 7% (three signs) of what the signs tell about the next, all of it in pairs. Its result document says what that leaves open: *pair terms accumulate as more far signs are taken together, and this was measured for two and three only.* The learner's far part does not read two or three signs. It reads a superposition of all of them. By `IlmTheory.Pairs.pairsOnly_iff_quadratic_reading`, what pairs of signs say is exactly what a quadratic reading of the superposed image adds to a linear one. So the size that decides whether the learner should be given that second reading is the difference between the two readings of the image of the whole far window, and it has not been measured.

A development look at the pairs of E81 (`scripts/dev_far_pair_structure.py`, on the 2^22 tokens after E81's test stretch) says where the pair term sits: between far signs of unlike kinds (kinds that share at most two turns of the tree carry 94 to 106% of it at 16 to 32 signs back), while for two far signs of the same kind the table of both gains nothing and the sum is over-sure (a fitted sharpness of 0.88).

## The one change

One measurement of the text; no learner is trained or changed.

* **Stream:** MiniMind's tokens in the order of the file (`data/e65/tokens.raw`). **Kinds:** the first six turns of each token's path in the learner's tree built from far company (the kinds by topic of the frozen development measurement; 62 to 64 kinds), for the far signs and for the next sign alike.
* **The far image:** for a set W of distances back, the vector n(t) that counts, kind by kind, the signs standing at the distances of W before position t. This is the superposed image of those signs with a one-hot image for each kind. Six windows: {16, 24}; 16 to 19; 16 to 23; 16 to 31; 16 to 47; 16 to 64 (2, 4, 8, 16, 32 and 49 signs).
* **Readings**, each a model of the kind of the next sign with log-probabilities, up to normalisation, given by
  * *none:* a constant for each kind of next sign;
  * *linear:* a constant and a linear reading of n;
  * *squares:* those and a term for the square of each coordinate of n (what two signs of the same kind say together);
  * *quadratic:* a constant, a linear reading and the full quadratic reading (every product of two coordinates);
  * *network* (windows of 2 and of 49 signs only): one hidden layer of 256 rectified units on n, then linear: a reading of the same image that is not confined to pairs.
* **Fit:** positions drawn from tokens 64 to 2^28 as 256 blocks of 2^16 consecutive positions at offsets fixed by seed 1, read once in that order, minibatches of 4,096, Adam (step 0.002 falling linearly to zero, the usual momenta), 4,096 steps, no pass repeated, no regularisation. Coordinates of n are centred and scaled by their mean and deviation over the first four blocks before products are taken; the span of each reading is unchanged by this. All readings of a window see the same positions in the same order.
* **Score:** the 2^22 positions that follow the stretch the development look used (tokens 281,018,368 to 285,212,672), which nothing has read. Losses in bits a sign; differences with standard errors over the 64 blocks of 2^16 positions.
* **Check of the estimator before any real position is read:** on a synthetic stream of the same length drawn from a known model with a linear and a quadratic term (64 kinds, window of 49), the fitted quadratic reading must recover at least 80% of the planted difference between the quadratic and the linear model, and the fitted linear reading must not be more than 0.002 bits above the best linear one. If the check fails, the number of steps or the step size may be changed, the change recorded, and the check repeated; nothing else, and not after real positions have been read.

Reported for each window: what the linear reading tells (none minus linear), what squares add (linear minus squares), what products of unlike kinds add (squares minus quadratic), their sum as a share of what the linear reading tells, and for the two windows named what the network adds to the linear reading.

## Predictions, fixed now

1. **A linear reading of the whole far window tells a good deal:** at 49 signs, at least 0.2 bits a sign.
2. **A second reading is worth having:** at 49 signs the quadratic reading adds at least 3% of what the linear reading tells, and less than 30%.
3. **Pair terms accumulate:** that share at 49 signs is at least twice the share at 2 signs.
4. **What kind of pair:** at 2 signs products of unlike kinds add more than squares; at 49 signs squares add more than products of unlike kinds (many signs of one topic are not as many witnesses).
5. **Most of what the image holds beyond a sum is in pairs:** at 49 signs the network adds to the linear reading no more than twice what the quadratic reading adds.

## Decision

* If prediction 2's lower bound holds, the learner is given a quadratic reading of its field (in a copy of the library while the workstation's run binds `ilm/mixer.py`), to be tested as a registered arm against E78's frozen arm, and the article states the measured share for the whole window beside the shares for two and three signs.
* If the quadratic reading adds less than 3% at 49 signs, pair terms do not accumulate into a part worth a second reading at this grain; the article says so and the reading is not built.
* If prediction 5 fails, the far part is to be designed for what the network finds and the quadratic does not (the split between squares and products, and the comparison at 2 signs, say whether that is saturation), and the article does not say that a quadratic reading holds what the far image holds beyond a sum.
* Every prediction is reported, held or failed. The fits are lower bounds on what each reading can tell (one pass, a fixed number of steps); the check above says how tight.

## Limits registered

Kinds, not tokens; kinds of the next sign by topic, which is what far signs speak of, not its place in the sentence. One text. The far image is a plain count over a window, where the learner's field fades and its images are learned. The near signs are left out, so nothing here measures a term between a near sign and a far one (the mixed term the learner reads through each last sign's gains).

## Resources

One thread at the lowest priority beside E71 and E80b. A stream of 285 million kinds (0.6 GB), under 3 GB in all; about 5 × 10^12 multiply-adds for a quadratic fit of one window; under four hours of wall clock.

## Recorded change before any real position was read (3 December 2026)

The check of the estimator was run as registered (256 blocks, 4,096 steps, step 0.002) and did not pass: on the synthetic stream the fitted quadratic reading recovered 75.0% of the planted difference (0.0662 of 0.0883 bits; the bar is 80%), while the fitted linear reading was 0.0006 bits above the linear reading with eight times the steps (the bar is 0.002). Its record is kept as `references/evidence/e82_far_window_readings/check_first.json`. An exploration on the synthetic stream alone (a quarter of the blocks) showed that a larger step or smaller minibatches make the quadratic fit worse, so the number of steps was doubled with everything about a step unchanged: 512 blocks of 2^16 positions drawn from the same fitting stretch with the same seed, read once, 8,192 steps of 4,096 positions, the step still falling linearly from 0.002 to zero. This is the one change the protocol allows. The check is repeated with it; the measurement uses whatever setting passes, for every window and reading alike.

