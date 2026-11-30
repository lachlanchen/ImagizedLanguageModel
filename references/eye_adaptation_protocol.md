# E41: the reader gets used to the page (registered protocol)

Registered 30 November 2026, before any code for this test was written. E39 and E40 were still scoring their last forms; what is cited from them is what had been printed by then.

## Observed

1. **The weight of shape against context sat at the edge of its grid.** In E39 the weight β was chosen from {0.25, 0.5, 1, 2, 4} and came out at 4 for the serif face and for handwriting. The eye's similarities are cosines that differ in the second decimal; they were never turned into probabilities. With one stored mean per sign the eye reads 80.6% of handwritten tokens alone and only 86.1% with context, where the trained network goes from 59.4% to 86.9%.
2. **A page is consistent and the reader does not use it.** In E40, with context, the eye reads 94–98% of tokens on most unseen print faces and 84–93% on faces that follow another region's conventions (a comma centred in its cell is read as a different comma every time it occurs). A person gets used to a typeface within a page: a form met many times is one sign, and every occurrence is evidence about which.

## Two changes, tested separately and together

**A. Calibration.** The eye's similarities become probabilities by one temperature: P(sign | cell) ∝ exp(similarity / T), with T the value that maximises the likelihood of the true signs on development cells (the six development faces; for handwriting, the development samples). The reader then applies Bayes' rule with no further weight: score = log P(sign | cell) + log p(sign | what has been read). T is found by a search over one number; no gradient step.

**B. Page consistency.** After a first reading, cells with the same description are one *form*. For each form, the evidence for each of its candidate signs is added up over all its occurrences on the page (shape once, context at every occurrence), the form is given the sign with the most evidence, and the page is read again. Three rounds. This is the decipherment of E24 and E27 started from a reading that is mostly right.

## Test

The 47 faces and the pages of E40 (first 512 windows of the test text), which the E40 eye has now been scored on; nothing in A or B is chosen on them. For each face: tokens read and bits above the canonical text for the E40 reading (β from its grid), with A, with B, and with both.

Secondary: real handwriting with stored means (the E39 page), with A; B does not apply as defined, because no two handwritten cells are the same.

## Predictions, fixed now

1. With A and B together the median face is read at 98% of its tokens or more, and at least 35 of the 47 faces are within 0.20 bits of the canonical text (the two E40 predictions, now with the reader adapting).
2. B helps most where E40 was worst: on the faces E40 read at under 93% of tokens with context, B raises the share by at least five points on average.
3. With A, handwriting read from stored means is within 0.50 bits.

## Decision

* **The reader gets used to a typeface** if prediction 1 holds.
* Each prediction is reported as met or missed, with every face listed.

## Resources

CPU only, 2 threads, 6 GB. No training. Saved face by face.
