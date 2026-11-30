# E42: page consistency with the prior counted once (registered protocol)

Registered 30 November 2026, before any code for this test was written, while E41 was still running.

## Observed failure, and its cause

E41's page-consistency rule adds, for each form on the page, log p(sign | context) over all the form's occurrences. On the first two faces it scored, the faces E40 read best, it lowers the share of tokens read from 98.4% and 98.6% to 94.4% and 94.7%.

The rule is wrong, and not by accident of implementation. For a form with unknown sign c seen at n places with contexts x₁ … xₙ, Bayes' rule gives

  P(c | shape, x₁ … xₙ) ∝ P(shape | c) · P(c) · ∏ᵢ P(xᵢ | c) = P(shape | c) · P(c) · ∏ᵢ [ P(c | xᵢ) / P(c) ].

Each occurrence contributes the *ratio* of the sign's probability in that context to its base rate; the base rate itself enters once. Adding log p(c | xᵢ) counts the base rate n times, so a frequent sign wins any form that occurs often, whatever its shape. E41's rule is kept running to its end and will be reported as it is; this test replaces its rule.

## One change

The pooled evidence for sign c of a form with occurrences i = 1 … n is

  shape(c) + log P(c) + Σᵢ [ log p(c | xᵢ) − log P(c) ],

with P(c) the sign's share of the training text (add-one smoothed over the inventory) and everything else as in E40: the same eye, candidates, shape weight β chosen per face on the development page, and first reading. Three rounds, each re-reading the page with the forms' new signs. For a form that occurs once this is the E40 reading.

## Test

The 47 faces and pages of E40 (first 512 windows of the test text). For each face: tokens read and bits above canonical for the E40 reading and after pooling.

## Predictions, fixed now

1. No face is read worse by more than one point of tokens.
2. On the faces E40 read at under 93% of tokens with context, pooling raises the share by at least five points on average.
3. The median face is read at 96% of its tokens or more (E40: 94.1%).

## Decision

* **The reader gets used to a typeface** if predictions 1 and 2 hold.
* Each prediction is reported as met or missed, with every face listed.

## Resources

CPU only, 2 threads, 5 GB. No training. Saved face by face.
