# E38: do meaning images compose? (result)

**They compose by addition, by the registered rule, and less strongly than predicted. The sum of two characters' meaning images ranks the right word first among 4,817 for 3.9% of words; the better single character does so for 2.4% (difference 1.5 points [0.9, 2.0]); chance is 0.02%. Both quantitative predictions failed: the sum is 1.6 times the better single character, not twice, and 186 times chance, not a thousand. The element-wise product, registered as secondary, does better than the sum: 7.2%.**

[Protocol](meaning_composition_protocol.md) · [frozen result](evidence/e38_meaning_composition/result.json) · code `scripts/e38_meaning_composition.py`

Everything is counted from 2²³ characters of Chinese Wikipedia; nothing is fitted. A word is a pair of adjacent Chinese characters seen at least 100 times with at least 3 bits of mutual attraction (4,817 pairs). Each character's image was rebuilt without its occurrences inside the word being tested.

## Registered endpoints

Each word image is ranked by cosine similarity to the composed image.

| Composition | own word ranked first | within the first ten | median rank | mean cosine to own word |
|---|---|---|---|---|
| **Sum of the two images** (registered) | **3.86%** | 25.4% | 53 | 0.356 |
| First character alone | 2.39% | 16.1% | 149 | 0.278 |
| Second character alone | 1.79% | 16.8% | 136 | 0.284 |
| Element-wise product (secondary) | 7.20% | 27.7% | 56 | 0.222 |
| Mismatched characters (control) | 0.02% | 0.19% | 2,385 | 0.172 |
| Chance | 0.02% | 0.21% | 2,409 | |

Sum minus the better single character, share ranked first: +1.47 points [0.89, 2.03] (bootstrap over words).

## Decision and predictions, as registered

* **Meaning images compose by addition** (sum above the better single character, interval above zero): **yes**.
* Predicted: the sum is first for more than twice as many words as the better single character. **No**: 1.6 times.
* Predicted: more than a thousand times chance. **No**: 186 times.
* The product does better than the sum at rank one (7.2% against 3.9%) and about the same by median rank (56 against 53). The registered composition stays the sum.

## Reading

* A word's image is closer to the sum of its characters' images than to either character's, with the characters never having seen the word. The control shows the effect is the pairing and not the method.
* The product keeps only the associations both characters share. It is sharper at the top of the ranking and no better overall, which is what an intersection does: when both characters point at the word's contexts the answer is exact, and when one does not, nothing is left. Addition is the superposition of `superpose_merge`; the product is closer to requiring every part to agree.
* **What does not compose is what should not** (descriptive). The words composed worst are transliterations and names, whose characters are used for sound: 撒冷 and 路撒 (from 耶路撒冷, Jerusalem), 淋巴 (lymph), 模特 (model), 高卢 (Gaul), 少奇 (a given name), 水滸. The words composed best are numerals and grammatical pairs: 十五, 二十, 三十, 他們, 我们, 但是.

## Limits

* "Word" is a statistical stand-in; the text has no word boundaries, and some pairs are fragments of longer words (路撒, 克斯).
* One corpus, one window (two positions), one image size.
* Ranking among 4,817 words is a hard task for a field of near neighbours; a rank of 53 in the median is far from retrieval one could use.
* The lists of best and worst words were read after the endpoints and are descriptive.
