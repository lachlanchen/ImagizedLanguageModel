# E45: the base rate is the reader's own average on the page (result)

**The base rate was the fault. With the base rate of a sign measured as the reader's own average probability for it over the page, three rounds of pooling raise the median of the 47 faces from 94.1% to 97.0% of tokens read (E42: 96.4%), 57 of 58 faces are read better, and 1 is read worse by more than a point (E42: six of 47). Dela Gothic One, which collapsed from 35% to 4% in E42, goes from 35% to 51%. No weight is trained and the rule has no setting.**

[Protocol](eye_page_rate_protocol.md) · [frozen result](evidence/e45_eye_page_rate/result.json) · code `scripts/e45_eye_page_rate.py`, `ilm/reader.py` (`_settle`) · theory `page_rate_log_ratio_nonpos`, `pooled_posterior` in `formal/ilm_theory/IlmTheory/Eye.lean`

## Registered endpoints

Tokens are those shown in the face, on the first 512 windows of the test text.

| 47 faces of E40 | first reading | E42 (frequency as base rate) | **this test (page average)** |
|---|---|---|---|
| Median share of tokens read | 94.1% | 96.4% | **97.0%** |
| Faces at 97% or more | 9 | 19 | 24 |
| Faces within 0.20 bits of canonical | 11 | 24 | 28 |
| Median bits above canonical | 0.32 | 0.18 | 0.15 |

Eleven fresh faces of E43: median 95.7% → 98.3%.

All 58 faces: read better 57; worse by more than a point 1 (RampartOne).

The three faces E42 made worse:

| Face | first reading | E42 | this test |
|---|---|---|---|
| Mochiy Pop One | 90.9% | 84.2% | 98.0% |
| LXGW Marker Gothic | 87.6% | 80.4% | 96.6% |
| Huninn | 87.4% | 86.1% | 89.6% |

**The check (second variant).** Keeping a round only if the evidence total of the new reading is higher: 19 faces better than at first, 0 worse by more than a point, median of the 47 94.4%. It refuses many rounds that would have helped.

| Face (47 of E40) | first reading | E42 | this test | bits above, first | bits above, this test |
|---|---|---|---|---|---|
| KiwiMaru | 97.8% | 99.0% | 99.3% | 0.10 | 0.02 |
| IBMPlexSansJP | 98.3% | 99.6% | 99.2% | 0.07 | 0.02 |
| BIZUDMincho | 98.6% | 99.5% | 99.1% | 0.07 | 0.03 |
| KleeOne-SemiBold | 97.0% | 98.7% | 98.9% | 0.18 | 0.07 |
| BIZUDGothic | 98.3% | 98.9% | 98.8% | 0.10 | 0.07 |
| ZenMaruGothic | 97.5% | 98.4% | 98.8% | 0.14 | 0.07 |
| KleeOne | 96.9% | 98.6% | 98.6% | 0.18 | 0.08 |
| SawarabiGothic | 95.6% | 98.1% | 98.5% | 0.23 | 0.09 |
| NewTegomin | 95.2% | 98.6% | 98.5% | 0.26 | 0.06 |
| RocknRollOne | 95.9% | 98.4% | 98.4% | 0.20 | 0.09 |
| ZenKakuGothicNew | 97.7% | 97.9% | 98.3% | 0.12 | 0.08 |
| MPLUSRounded1c | 97.5% | 98.1% | 98.2% | 0.14 | 0.08 |
| ZenOldMincho | 96.5% | 98.6% | 98.2% | 0.17 | 0.07 |
| MPLUS1p | 97.4% | 97.9% | 98.1% | 0.14 | 0.09 |
| ShipporiAntique | 94.3% | 96.2% | 98.0% | 0.30 | 0.09 |
| HinaMincho | 95.8% | 98.3% | 98.0% | 0.23 | 0.09 |
| MochiyPopOne | 90.9% | 84.2% | 98.0% | 0.37 | 0.12 |
| Yomogi | 94.7% | 98.3% | 97.9% | 0.30 | 0.11 |
| DotGothic16 | 96.2% | 97.4% | 97.9% | 0.21 | 0.11 |
| ShipporiMincho | 94.4% | 97.9% | 97.6% | 0.28 | 0.09 |
| SawarabiMincho | 91.6% | 97.6% | 97.1% | 0.37 | 0.13 |
| KaiseiDecol | 94.2% | 96.8% | 97.0% | 0.31 | 0.15 |
| KaiseiHarunoUmi | 94.2% | 96.8% | 97.0% | 0.31 | 0.15 |
| KaiseiOpti | 94.2% | 96.8% | 97.0% | 0.31 | 0.15 |
| KaiseiTokumin | 94.1% | 96.8% | 97.0% | 0.31 | 0.16 |
| Stick | 94.9% | 96.4% | 96.9% | 0.32 | 0.20 |
| LXGWMarkerGothic | 87.6% | 80.4% | 96.6% | 0.64 | 0.20 |
| ReggaeOne | 88.5% | 96.0% | 96.4% | 0.55 | 0.19 |
| Iansui | 89.6% | 94.6% | 95.6% | 0.49 | 0.21 |
| YuseiMagic | 89.5% | 91.8% | 95.5% | 0.63 | 0.29 |
| ZenKurenaido | 91.7% | 95.4% | 95.4% | 0.45 | 0.22 |
| LXGWWenKaiMonoTC | 90.0% | 94.9% | 95.4% | 0.49 | 0.19 |
| PottaOne | 87.2% | 92.7% | 95.2% | 0.73 | 0.28 |
| ChocolateClassicalSans | 93.3% | 94.9% | 95.1% | 0.34 | 0.20 |
| CactusClassicalSerif | 86.1% | 93.0% | 94.4% | 0.68 | 0.26 |
| Murecho[wght] | 91.9% | 93.9% | 94.3% | 0.46 | 0.28 |
| YujiMai | 89.9% | 94.2% | 94.0% | 0.56 | 0.29 |
| YujiSyuku | 90.2% | 94.5% | 94.0% | 0.56 | 0.29 |
| YujiBoku | 88.3% | 92.5% | 92.8% | 0.67 | 0.36 |
| TrainOne | 78.4% | 90.7% | 90.8% | 0.95 | 0.47 |
| ZenAntiqueSoft | 85.1% | 90.0% | 89.8% | 0.89 | 0.55 |
| Huninn | 87.4% | 86.1% | 89.6% | 0.52 | 0.36 |
| ZenAntique | 84.1% | 89.5% | 89.3% | 0.95 | 0.58 |
| HachiMaruPop | 84.0% | 84.6% | 87.2% | 0.87 | 0.58 |
| WDXLLubrifontTC | 55.5% | 31.9% | 61.0% | 2.84 | 2.15 |
| DelaGothicOne | 34.8% | 4.4% | 50.9% | 3.41 | 2.27 |
| RampartOne | 17.2% | 0.6% | 8.2% | 4.13 | 3.89 |

| Fresh face (E43) | first reading | | this test | bits above, first | bits above, this test |
|---|---|---|---|---|---|
| ZenKakuGothicNew-Bold | 97.9% |  | 98.9% | 0.12 | 0.06 |
| NotoSerifKR[wght] | 97.8% |  | 98.8% | 0.13 | 0.04 |
| ZenMaruGothic-Bold | 97.7% |  | 98.7% | 0.13 | 0.07 |
| BIZUDPMincho | 95.6% |  | 98.6% | 0.22 | 0.05 |
| BIZUDPGothic | 95.7% |  | 98.5% | 0.19 | 0.09 |
| ZenKakuGothicAntique | 97.7% |  | 98.3% | 0.12 | 0.08 |
| MPLUS1Code[wght] | 97.4% |  | 98.0% | 0.13 | 0.09 |
| ShipporiMinchoB1 | 94.2% |  | 97.5% | 0.28 | 0.09 |
| KaiseiDecol-Bold | 93.8% |  | 96.6% | 0.33 | 0.15 |
| MPLUS2[wght] | 84.2% |  | 86.6% | 0.78 | 0.54 |
| MochiyPopPOne | 84.9% |  | 85.8% | 0.76 | 0.54 |

## Predictions and decision, as registered

1. At most three of the 58 faces read worse than at first by more than a point: **yes** (1).
2. Mochiy Pop One, LXGW Marker Gothic and Huninn each no worse than at first by more than a point: **yes**.
3. Median of the 47 faces at least 96.4%: **yes** (97.0%).
* **The base rate was the fault** (predictions 1 and 2): **yes**.

## Reading

* The ratio in `pooled_posterior` is to the marginal of the same distribution whose conditionals are used. A count memory's back-off gives a rare sign more probability at unseen contexts than its frequency in the text, so dividing by that frequency made the rare sign look called-for everywhere. Dividing by the reader's own average over the page removes it: by `page_rate_log_ratio_nonpos` a sign's log-ratios over the page sum to at most zero, and it gains only where a context calls for it more than the page does in general.
* The base rate is measured in the same pass that reads the page. No table of frequencies is needed, which also makes the rule right for a page whose subject changes what is common.
* The check is not needed and costs most of the gain. With the right base rate the pooled reading is safe by itself on these faces.

## Limits

* Neither group of faces is blind: the 47 had been scored by E40 and E42 and one of them was used for the diagnosis; the eleven had been scored by E43's check. The rule has no setting and was fixed by derivation.
* Forms are exact repeats, as in a typeface. Handwriting needs forms that are groups of similar cells; not tested.
* 32,768 targets per face.
