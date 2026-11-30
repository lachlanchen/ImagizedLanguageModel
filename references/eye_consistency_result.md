# E42: page consistency with the prior counted once (result)

**It works on most faces and fails the registered decision. Giving every form on a page one sign, chosen by adding up over its occurrences how much more probable each candidate is in that context than in general, raises the median face from 94.1% to 96.4% of tokens read (prediction 3, met), makes 41 of 47 faces better, and takes the number of faces within 0.20 bits of the canonical text from 11 to 24. Six faces are read worse by more than a point (prediction 1, failed), among them the three display faces that were hardly read to begin with, which collapse; and the faces first read at under 93% do not gain five points on average (prediction 2, failed: −0.3, because of those collapses). No weight is trained and nothing was chosen on these faces.**

[Protocol](eye_consistency_protocol.md) · [frozen result](evidence/e42_eye_consistency/result.json) · code `scripts/e42_eye_consistency.py` · theory `pooled_posterior`, `naive_pooling_overcounts`, `pooled_right_above_threshold` in `formal/ilm_theory/IlmTheory/Eye.lean`

## Registered endpoints

Forty-seven faces, first 512 windows of the test text (32,768 targets); tokens are those shown in the face.

| | first reading (E40) | after three rounds of pooling |
|---|---|---|
| Median share of tokens read | 94.1% | **96.4%** |
| Faces at 97% or more | 9 | 19 |
| Faces at 90% or more | 30 | 38 |
| Faces within 0.20 bits of the canonical text | 11 | 24 |
| Median bits above canonical | 0.32 | 0.18 |

Faces read better: 41. Worse by more than one point: 6.

| Face | tokens, first reading | tokens, pooled | bits above, first | bits above, pooled |
|---|---|---|---|---|
| IBMPlexSansJP | 98.3% | 99.6% | 0.07 | 0.02 |
| BIZUDMincho | 98.6% | 99.5% | 0.07 | 0.02 |
| KiwiMaru | 97.8% | 99.0% | 0.10 | 0.04 |
| BIZUDGothic | 98.3% | 98.9% | 0.10 | 0.08 |
| KleeOne-SemiBold | 97.0% | 98.7% | 0.18 | 0.08 |
| KleeOne | 96.9% | 98.6% | 0.18 | 0.09 |
| NewTegomin | 95.2% | 98.6% | 0.26 | 0.06 |
| ZenOldMincho | 96.5% | 98.6% | 0.17 | 0.07 |
| RocknRollOne | 95.9% | 98.4% | 0.20 | 0.10 |
| ZenMaruGothic | 97.5% | 98.4% | 0.14 | 0.08 |
| HinaMincho | 95.8% | 98.3% | 0.23 | 0.10 |
| Yomogi | 94.7% | 98.3% | 0.30 | 0.11 |
| MPLUSRounded1c | 97.5% | 98.1% | 0.14 | 0.09 |
| SawarabiGothic | 95.6% | 98.1% | 0.23 | 0.10 |
| ZenKakuGothicNew | 97.7% | 97.9% | 0.12 | 0.09 |
| ShipporiMincho | 94.4% | 97.9% | 0.28 | 0.09 |
| MPLUS1p | 97.4% | 97.9% | 0.14 | 0.10 |
| SawarabiMincho | 91.6% | 97.6% | 0.37 | 0.12 |
| DotGothic16 | 96.2% | 97.4% | 0.21 | 0.15 |
| KaiseiTokumin | 94.1% | 96.8% | 0.31 | 0.18 |
| KaiseiDecol | 94.2% | 96.8% | 0.31 | 0.18 |
| KaiseiHarunoUmi | 94.2% | 96.8% | 0.31 | 0.18 |
| KaiseiOpti | 94.2% | 96.8% | 0.31 | 0.18 |
| Stick | 94.9% | 96.4% | 0.32 | 0.24 |
| ShipporiAntique | 94.3% | 96.2% | 0.30 | 0.18 |
| ReggaeOne | 88.5% | 96.0% | 0.55 | 0.21 |
| ZenKurenaido | 91.7% | 95.4% | 0.45 | 0.24 |
| LXGWWenKaiMonoTC | 90.0% | 94.9% | 0.49 | 0.22 |
| ChocolateClassicalSans | 93.3% | 94.9% | 0.34 | 0.22 |
| Iansui | 89.6% | 94.6% | 0.49 | 0.26 |
| YujiSyuku | 90.2% | 94.5% | 0.56 | 0.31 |
| YujiMai | 89.9% | 94.2% | 0.56 | 0.31 |
| Murecho[wght] | 91.9% | 93.9% | 0.46 | 0.31 |
| CactusClassicalSerif | 86.1% | 93.0% | 0.68 | 0.35 |
| PottaOne | 87.2% | 92.7% | 0.73 | 0.46 |
| YujiBoku | 88.3% | 92.5% | 0.67 | 0.46 |
| YuseiMagic | 89.5% | 91.8% | 0.63 | 0.53 |
| TrainOne | 78.4% | 90.7% | 0.95 | 0.52 |
| ZenAntiqueSoft | 85.1% | 90.0% | 0.89 | 0.60 |
| ZenAntique | 84.1% | 89.5% | 0.95 | 0.63 |
| Huninn | 87.4% | 86.1% | 0.52 | 0.57 |
| HachiMaruPop | 84.0% | 84.6% | 0.87 | 0.70 |
| MochiyPopOne | 90.9% | 84.2% | 0.37 | 0.63 |
| LXGWMarkerGothic | 87.6% | 80.4% | 0.64 | 0.94 |
| WDXLLubrifontTC | 55.5% | 31.9% | 2.84 | 3.72 |
| DelaGothicOne | 34.8% | 4.4% | 3.41 | 4.62 |
| RampartOne | 17.2% | 0.6% | 4.13 | 4.59 |

## Predictions and decision, as registered

1. No face is read worse by more than one point: **no**. Six are: Rampart One, Dela Gothic One, WDXL Lubrifont (17%, 35%, 56% → 1%, 4%, 32%), LXGW Marker Gothic (87.6% → 80.4%), Mochiy Pop One (90.9% → 84.2%), Huninn (87.4% → 86.1%).
2. Faces first read at under 93% gain five points on average: **no**, −0.3 over those 22 faces. Without the three collapsing display faces the 19 others gain 3.9 points.
3. The median face is read at 96% or more: **yes**, 96.4%.
* **The reader gets used to a typeface** (predictions 1 and 2): **not by the registered rule.**

## Reading

* **The derivation was the difference.** E41's rule added log p(sign | context) at every occurrence and lowered the two best faces from 98.4% and 98.6% to 94.4% and 94.7%. The rule here adds log p(sign | context) − log P(sign), and raises them to 98.9% and 99.5%. The base rate belongs in the sum once (`pooled_posterior`); counted at every occurrence it hands every common form to a frequent sign (`naive_pooling_overcounts`).
* **Ordinary faces are now read nearly as well as the canonical one.** Fourteen faces are within 0.10 bits; IBM Plex Sans JP and BIZ UDMincho are read at 99.5–99.6% from one printed example per sign in another face.
* **Below a threshold, pooling makes things worse**, as `pooled_right_above_threshold` says it can: a form's occurrences vote, and when most of their contexts are misread the vote is wrong and every occurrence follows it. The three display faces start at 17–56% and collapse. Three faces that start at 87–91% also lose ground; all forms are updated at once from the previous reading, so a round is not guaranteed to make the page more probable.
* **What is missing is a check.** The reader can compute, without knowing the answer, how probable a whole reading is: its shapes' fit plus its text's probability under its own memories. A round of pooling should be kept only if that number goes up. That test is [E43](eye_selfcheck_protocol.md).

## Limits

* The same 47 faces as E40, on which the first reading had already been scored; nothing in the pooling rule was chosen on them.
* 32,768 targets per face.
* Forms are exact: in a typeface every occurrence of a character is the same image. Handwriting has no two cells alike and needs forms that are groups of similar cells; not tested.
