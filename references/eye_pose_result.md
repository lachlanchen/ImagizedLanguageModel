# E40: the eye keeps where the mark was (result)

**Keeping the pose is right; the two stronger predictions fail. On 47 typefaces that nothing had been scored on, the eye with six pose numbers reads more tokens than the E39 eye on 45 (prediction: at least 40). With context the median face is read at 94.1% of its tokens (predicted 97% or more) and 11 faces are within 0.20 bits of the canonical text (predicted 35 or more). Raw pixels read 38% at the median. Thirty faces are read above 90%, nine above 97%, and three display faces are hardly read at all. No weight was trained and no face was seen before it was scored.**

[Protocol](eye_pose_protocol.md) · [frozen result](evidence/e40_eye_pose/result.json) · [design chosen on development faces](evidence/e40_eye_pose/design.json) · code `ilm/eye.py`, `scripts/e40_eye_pose.py`

## Design, chosen on development faces only

Share of development-text tokens read from canonical prototypes alone, mean of the six development faces: 55.2% for the E39 eye; 59.1% with pose weight κ = 1; lower for every larger κ. Thinning strokes to one pixel lowered it (46.9% without pose) and was not adopted. Chosen: κ = 1, no thinning.

## Confirmatory test: 47 faces never scored before

Tokens are those shown in the face. Alone: the full test text. With context: the first 512 windows (32,768 targets), bits per character above the canonical text on those windows.

| | raw pixels | E39 eye | eye with pose | eye with pose and context |
|---|---|---|---|---|
| Median share of tokens read | 38.0% | 76.0% | 79.3% | **94.1%** |
| Median share of the face's characters named | 31.0% | 86.1% | 86.9% | |

Faces read at 97% or more with context: 9. At 90% or more: 30. Within 0.20 bits of canonical: 11. The new eye reads more tokens than the E39 eye on 45 of 47.

| Face | characters | raw pixels | E39 eye | eye | eye with context | bits above canonical |
|---|---|---|---|---|---|---|
| BIZUDMincho | 10,177 | 63% | 86% | 87% | 98.6% | 0.07 |
| BIZUDGothic | 10,179 | 59% | 89% | 89% | 98.3% | 0.10 |
| IBMPlexSansJP | 7,265 | 62% | 84% | 90% | 98.3% | 0.07 |
| KiwiMaru | 7,264 | 41% | 85% | 90% | 97.8% | 0.10 |
| ZenKakuGothicNew | 7,131 | 56% | 83% | 89% | 97.7% | 0.12 |
| ZenMaruGothic | 7,187 | 57% | 80% | 88% | 97.5% | 0.14 |
| MPLUSRounded1c | 5,724 | 55% | 86% | 87% | 97.5% | 0.14 |
| MPLUS1p | 5,852 | 55% | 85% | 86% | 97.4% | 0.14 |
| KleeOne-SemiBold | 8,479 | 25% | 83% | 83% | 97.0% | 0.18 |
| KleeOne | 8,480 | 17% | 80% | 81% | 96.9% | 0.18 |
| ZenOldMincho | 7,185 | 43% | 78% | 81% | 96.5% | 0.17 |
| DotGothic16 | 7,233 | 35% | 76% | 82% | 96.2% | 0.21 |
| RocknRollOne | 7,231 | 35% | 81% | 83% | 95.9% | 0.20 |
| HinaMincho | 7,271 | 32% | 74% | 76% | 95.8% | 0.23 |
| SawarabiGothic | 5,063 | 59% | 86% | 87% | 95.6% | 0.23 |
| NewTegomin | 6,733 | 24% | 79% | 82% | 95.2% | 0.26 |
| Stick | 7,232 | 9% | 80% | 83% | 94.9% | 0.32 |
| Yomogi | 7,277 | 27% | 81% | 83% | 94.7% | 0.30 |
| ShipporiMincho | 13,958 | 61% | 79% | 84% | 94.4% | 0.28 |
| ShipporiAntique | 13,951 | 69% | 83% | 84% | 94.3% | 0.30 |
| KaiseiDecol | 7,200 | 41% | 74% | 76% | 94.2% | 0.31 |
| KaiseiHarunoUmi | 7,200 | 40% | 72% | 76% | 94.2% | 0.31 |
| KaiseiOpti | 7,200 | 41% | 74% | 76% | 94.2% | 0.31 |
| KaiseiTokumin | 7,200 | 40% | 72% | 75% | 94.1% | 0.31 |
| ChocolateClassicalSans | 21,819 | 72% | 92% | 87% | 93.3% | 0.34 |
| Murecho[wght] | 2,946 | 44% | 69% | 70% | 91.9% | 0.46 |
| ZenKurenaido | 7,187 | 17% | 66% | 74% | 91.7% | 0.45 |
| SawarabiMincho | 3,729 | 58% | 76% | 79% | 91.6% | 0.37 |
| MochiyPopOne | 13,095 | 41% | 80% | 83% | 90.9% | 0.37 |
| YujiSyuku | 7,231 | 7% | 62% | 63% | 90.2% | 0.56 |
| LXGWWenKaiMonoTC | 16,364 | 22% | 80% | 80% | 90.0% | 0.49 |
| YujiMai | 7,231 | 6% | 60% | 63% | 89.9% | 0.56 |
| Iansui | 10,618 | 21% | 78% | 79% | 89.6% | 0.49 |
| YuseiMagic | 7,088 | 20% | 69% | 73% | 89.5% | 0.63 |
| ReggaeOne | 7,232 | 17% | 66% | 68% | 88.5% | 0.55 |
| YujiBoku | 7,231 | 4% | 55% | 58% | 88.3% | 0.67 |
| LXGWMarkerGothic | 13,519 | 26% | 72% | 75% | 87.6% | 0.64 |
| Huninn | 10,267 | 51% | 81% | 82% | 87.4% | 0.52 |
| PottaOne | 6,810 | 9% | 61% | 65% | 87.2% | 0.73 |
| CactusClassicalSerif | 21,751 | 51% | 73% | 76% | 86.1% | 0.68 |
| ZenAntiqueSoft | 7,184 | 38% | 57% | 65% | 85.1% | 0.89 |
| ZenAntique | 7,184 | 39% | 54% | 62% | 84.1% | 0.95 |
| HachiMaruPop | 7,138 | 31% | 65% | 66% | 84.0% | 0.87 |
| TrainOne | 3,485 | 11% | 47% | 48% | 78.4% | 0.95 |
| WDXLLubrifontTC | 12,392 | 9% | 39% | 41% | 55.5% | 2.84 |
| DelaGothicOne | 8,244 | 1% | 18% | 19% | 34.8% | 3.41 |
| RampartOne | 7,232 | 5% | 7% | 10% | 17.2% | 4.13 |

## Predictions and decisions, as registered

1. The new eye reads more tokens than the E39 eye on at least 40 of 47 faces: **yes**, 45. **Keeping the pose is right.**
2. With context the median face is read at 97% or more: **no**, 94.1%.
3. At least 35 faces within 0.20 bits: **no**, 11.
* **The eye reads typefaces it has never seen** (predictions 2 and 3): **not by the registered bars.**

## Secondary: the E39 forms again (the serif face is not blind here)

With context on the first 512 windows.

| Form | eye alone, tokens | eye with context, tokens | bits above canonical |
|---|---|---|---|
| Noto Serif, from print alone | 90.0% (E39: 84.5%) | 98.1% | 0.098 |
| ZCOOL QingKe HuangYou, from print alone | 40.7% | 53.2% | 2.865 |
| Real handwriting, stored means | 81.3% (E39: 80.6%) | 89.4% | 0.527 |
| Oracle bone, stored means | 61.0% | 75.0% | 0.770 |
| Bronze, stored means | 55.7% | 71.2% | 1.093 |
| Seal, stored means | 57.0% | 66.0% | 1.268 |
| Warring States, stored means | 44.8% | 56.6% | 1.898 |

The comma and the closing quotation mark are no longer confused on the serif face (alone 84.5% → 90.0% of tokens).

## Reading

* **Plain print is read at sight.** The best seventeen faces, all ordinary text faces of several designers, are read at 95–99% of tokens with context, from one printed example per sign in a different face.
* **What is still missed has three causes.** (1) Other conventions: faces made for Taiwan and Hong Kong centre the comma and the full stop in the cell, where the canonical face puts them low and left, and use older forms of some characters (Cactus Classical Serif, Huninn, Iansui, LXGW WenKai TC: 86–90%). The same mark is then misread every time it occurs; a reader that used the consistency of a page would correct it, which is [E41](eye_adaptation_protocol.md). (2) Display faces whose strokes are outlines, stripes or solid blocks (Rampart One 17%, Dela Gothic One 35%, WDXL Lubrifont 56%, Train One 78%): a gradient sees an outline as two strokes. (3) Brush and pen faces (Yuji 88–90%, Hachi Maru Pop 84%), where shapes are redrawn, not restyled.
* **Thinning strokes did not help**, on development faces. Measuring ink by length is the right idea on paper and loses detail at 32 pixels.

## Limits

* Most of the 47 faces are Japanese designs with 3,000 to 14,000 of the inventory's characters; eight were used as input for training a network in the withdrawn E35 and none had been scored.
* Context readings are on 32,768 targets, an eighth of the test text.
* The intervals of the per-face bits are in the result file; the summary uses their means.
