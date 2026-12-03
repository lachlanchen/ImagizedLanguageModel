# E83: what the order of two past signs tells, by distance (result)

Protocol: [order_of_far_signs_protocol.md](order_of_far_signs_protocol.md), registered 3 December 2026 before the code. Script: `scripts/e83_order_of_far_signs.py`. Frozen result: `references/evidence/e83_order_of_far_signs/result.json` (every pair as it finished in `partial.jsonl`).

## What was measured

For two past places i < j, two models of the kind of the next sign: the table of the two kinds *in order* (E81's model) and the same table with the two places made indistinguishable, the two signs *as a bag*. Both are backed off to their best sum of one term for each sign, with the strength chosen on the stretch E81 used for that. The difference of their losses on 2^22 tokens that nothing had read (285,212,672 to 289,406,976) is what the order of the two signs tells, and it is what a sum of their images loses whatever reads the sum. Standard errors are over 64 blocks of 2^16 positions.

## Result

Bits a sign; the share is of what the two signs tell in order.

| distances back | by place (236 kinds): the two tell | order tells | share | by topic (247 kinds): the two tell | order tells | share |
|---|---|---|---|---|---|---|
| 1, 2 | 1.692 | 0.324 ± 0.003 | 19.1% | 2.189 | 0.278 ± 0.004 | 12.7% |
| 2, 3 | 0.801 | 0.152 ± 0.002 | 19.0% | 1.369 | 0.121 ± 0.003 | 8.8% |
| 4, 6 | 0.256 | 0.037 ± 0.001 | 14.4% | 0.857 | 0.029 ± 0.002 | 3.3% |
| 8, 12 | 0.115 | 0.0043 ± 0.0004 | 3.7% | 0.688 | 0.0009 ± 0.0006 | 0.1% |
| 16, 24 | 0.083 | −0.0013 ± 0.0002 | −1.5% | 0.604 | −0.0031 ± 0.0004 | −0.5% |
| 24, 32 | 0.075 | −0.0014 ± 0.0002 | −1.8% | 0.555 | −0.0031 ± 0.0003 | −0.6% |
| 32, 48 | 0.061 | −0.0045 ± 0.0007 | −7.4% | 0.510 | −0.0018 ± 0.0003 | −0.4% |
| 48, 64 | 0.052 | −0.0001 ± 0.0000 | −0.2% | 0.448 | −0.0019 ± 0.0003 | −0.4% |

From sixteen signs back the difference is negative at every pair and both grains: the model that does not know which of the two signs stood nearer predicts the next sign *better* than the model that does. The protocol said this could happen and why: the bag pools the two orders and has twice the counts in a cell. That it does happen means the order of two far signs is worth less than the counts it costs to keep it apart, at 2^28 tokens.

Beside it, the same difference between the two sums alone (what the place of a sign tells when signs only add): 0.220 and 0.213 bits at (1, 2), 0.009 and 0.007 at (4, 6), and at most 0.001 from (16, 24) on at either grain. A far sign says the same thing from either of two far places.

The part that needs both signs is found larger by the bag far back, again because it has the counts: by topic 0.018, 0.013, 0.010 and 0.009 bits at the four far pairs against 0.015, 0.010, 0.008 and 0.007 in order (3.0%, 2.4%, 2.0% and 2.0% of what the two tell). By place the bag finds 0.0069, 0.0060 and 0.0045 (± 0.0008) bits at (16, 24), (24, 32) and (32, 48) and none at (48, 64); the table in order finds 0.0056 and 0.0047 at the first two and none after, as E81 found none from 32 signs back. E81's far pair term is therefore a term between two signs whichever stood where: it is in the image, and a linear reading misses it. With the two orders pooled it is somewhat larger, and reaches further back by place, than E81's tables in order could show.

## Predictions

| | prediction | outcome |
|---|---|---|
| 1 | Near, order tells much: at (1, 2) at least 20% at both grains | **failed**: 19.1% by place, 12.7% by topic |
| 2 | The share falls: (1, 2) above (4, 6) above (16, 24), both grains | held: 19.1 > 14.4 > −1.5 and 12.7 > 3.3 > −0.5 |
| 3 | Far, by place: under 1% and under 0.001 bits from (16, 24) on | held: every value negative |
| 4 | Far, by topic: under 2% and under 0.005 bits from (16, 24) on | held: every value negative |

Three of four held. The one that failed overstated the near effect: order between the last two signs tells a fifth of what they tell by place and an eighth by topic, not more. A bag of the last two signs keeps 1.368 of the 1.692 bits they tell by place and 1.911 of 2.189 by topic. Most of what two neighbouring signs say together and not apart is a term between the two that does not depend on which came first: the table of the bag is 0.877 bits below the sum in which a sign says the same at either place (by place; 0.699 by topic), where the table in order is 0.981 below the sum that knows the places (0.763).

## Decision, by the registered rule

Predictions 3 and 4 hold, so the article states that from sixteen signs back two signs tell as a bag what they tell in order, to within the shares measured, and that the superposed image is a sufficient record of two far signs to that precision. What a linear reading of it misses (E81) is a matter of how the image is read, not of what it keeps.

Together with the theorems this places the open design question. `IlmTheory.Bag.exists_reading_of_image`: for a source whose weights do not depend on order, one reading of the image gives every prediction. `IlmTheory.Bag.mixture_predictive_softmax`: if the source is a mixture of topics, that reading is a linear reading for each topic, made into shares, and then a mixture of the topics' own predictions; `twoTopics_not_linear_reading`: it is not a linear reading. Which second reading the far image needs is measured by E82.

## Limits

As registered: two signs; kinds, not tokens; one text. Order here includes distance. The measurement cannot show that two particular words far apart mean the same in either order. It also does not say that order is absent far back, only that with tables fitted on 2^28 tokens it is worth less than nothing: a larger text could find a small positive term, bounded by what the place of a sign tells in a sum (under 0.001 bits) plus the difference of the pair terms.

## Conditions

One thread at the lowest priority, beside E71's plain arm, E80b, E82's check and two development scripts; 154 and 179 seconds of tables after the kinds were made. No change to the script after the first number was seen.
