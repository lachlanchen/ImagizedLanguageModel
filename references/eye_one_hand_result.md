# E46: getting used to one person's handwriting (result)

**The reader gets used to a hand. All three registered predictions hold. On ten pages each written in one sample number of the handwriting set, the share of handwritten tokens read rises from 88.6% at the first reading to 95.1% after three rounds of getting used to the page (median of the ten); every page gains, the smallest by 3.2 points; and all ten pages are within 0.50 bits of the canonical text, the bar that a trained network (E33) and reading mixed samples (E39) both missed. No weight is trained.**

[Protocol](eye_one_hand_protocol.md) · [frozen result](evidence/e46_eye_one_hand/result.json) · code `scripts/e46_eye_one_hand.py`, `ilm/reader.py` (`read_page(..., memory=...)`)

## Registered endpoints

First 512 windows of the test text; a token is handwritten where the sample number has the character. The eye reads from the canonical cells and the stored means of the training samples (numbers 0–39) and of the historic stages; one weight of shape against context (β = 4) from a development page in sample number 40.

| Sample number | characters it has | tokens handwritten | images named by the eye alone | tokens read, first reading | tokens read, used to the page | bits above canonical, first | used to the page |
|---|---|---|---|---|---|---|---|
| 44 | 4,787 | 67% | 79.2% | 88.2% | **95.6%** | 0.60 | 0.20 |
| 45 | 4,787 | 67% | 82.4% | 87.0% | **92.7%** | 0.65 | 0.33 |
| 46 | 4,787 | 67% | 81.4% | 90.9% | **96.8%** | 0.46 | 0.14 |
| 47 | 4,787 | 67% | 81.6% | 86.3% | **93.1%** | 0.64 | 0.28 |
| 48 | 4,784 | 67% | 82.8% | 90.7% | **95.4%** | 0.49 | 0.24 |
| 49 | 4,199 | 63% | 86.3% | 90.6% | **95.2%** | 0.40 | 0.18 |
| 50 | 3,058 | 45% | 89.5% | 95.2% | **98.4%** | 0.17 | 0.05 |
| 51 | 1,248 | 8% | 84.8% | 89.0% | **95.1%** | 0.08 | 0.03 |
| 52 | 1,070 | 6% | 81.2% | 85.0% | **93.3%** | 0.07 | 0.04 |
| 53 | 1,045 | 6% | 81.3% | 85.1% | **93.6%** | 0.08 | 0.03 |

| | first reading | used to the page |
|---|---|---|
| Median share of handwritten tokens read | 88.6% | **95.1%** |
| Median bits above canonical | 0.43 | **0.16** |
| Pages within 0.50 bits | | 10 of 10 |

## Predictions and decision, as registered

1. Every page read at least as well after as at first, to within half a point: **yes**; the smallest change is +3.2 points.
2. The median page gains at least two points: **yes**, 6.0.
3. The median page within 0.50 bits after getting used to it: **yes**, 0.16.
* **The reader gets used to a hand:** **yes**.

## Reading

* A person's hand is consistent, and that is evidence. A character written oddly is written oddly every time; each place it occurs says what would make sense there, and the E45 rule adds those up with the page's own base rate. One in three of the tokens misread at first is recovered.
* This is the handwriting result the earlier tests did not reach. A network trained on 192,000 handwritten images read a mixed page at 86.9% with context and 0.57 bits; the eye with stored means read it at 86.1% and 0.66. On a page in one hand, the same eye and the same stored means reach 95.1% and 0.16 bits, with nothing trained.
* The stored means were made from other sample numbers. Nothing about the hand being read was known before the page.

## Limits

* Whether a sample number is one writer is not documented. The test needs only that a character's image repeats on the page, which is how the pages were built; a real page in one hand repeats a character with small differences, and forms would have to be groups of similar cells.
* Sample numbers above 48 have fewer characters, so less of their pages is handwritten (see the table); their bits above canonical are small for that reason.
* The careful traditional-Chinese hand of this set, 32,768 targets per page.
