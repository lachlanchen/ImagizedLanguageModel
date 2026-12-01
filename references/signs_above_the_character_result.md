# E58: the layer above the character in Chinese (result)

**In Chinese the character is the layer that carries meaning. Signs of two to four characters, found by counting which characters stand together, are real words and cover 58% of the test text; but the count system built over them reads worse than the character system (5.888 against 5.405 bits per character), and joined page by page the two reach 5.384: 0.021 bits better [0.018, 0.024]. The layer above the letter in English was worth 0.376 ([E57](layers_of_signs_result.md)). Three of four predictions hold and the registered decision holds; the prediction that 60% of the test text lies inside such signs fails.**

[Protocol](signs_above_the_character_protocol.md) · [frozen result](evidence/e58_signs_above_the_character/result.json) · sums per page `evidence/e58_signs_above_the_character/pages.npz` · code `scripts/e58_signs_above_the_character.py` · theory `formal/ilm_theory/IlmTheory/Layers.lean`

## The signs

17,409 pairs became signs in the first pass and 17,960 in the second (57,667 signs with the single characters; 1.59 characters per sign in the training text). The most frequent: 200 19 20 201 10 中国 ，但 使用 2年 以及 政府 主要 0年 中國 文化 包括 美國 16 其中 17 日本 （19 研究 198 美国 18 可以 194 一个 不同 国家 ，並 197 196 195 政治 其他 9年 人口 一些.

## The test text

262,080 characters in 4,095 pages of 64. The share of the character route, chosen on development text, is *a* = 0.9.

| | bits per character | against the character system |
|---|---|---|
| Character system (`models/reader_zh`: counts, page image, copy memory) | 5.405 | |
| Sign system alone (counts, cache, induction, copy memory over signs) | 5.888 | +0.483 [+0.463, +0.504] |
| Joined page by page | **5.384** | -0.021 [-0.024, -0.018] |
| The better of the two on each page (not a model) | 5.376 | |

The sign system is the better of the two on 13% of pages.

## Predictions, as registered

1. **The sign system alone is worse by at least 0.3 bits:** **holds**, 0.483.
2. **Joined, the layer helps a little (0.01 to 0.06, interval below zero):** **holds**, 0.021.
3. **Less than a fifth of the English gain of 0.376:** **holds**; it is 6% of it.
4. **At least 60% of the test text inside signs of two or more characters:** **fails**, 57.9% (65% of the training text, from which the signs were taken).

## Decision

* **In Chinese the character is the layer that carries meaning:** yes, as registered.

## Reading

* Two scripts, one model, opposite answers, and the answers follow where each script puts meaning. An English letter says nothing about what the page is about, and a memory of three letters ends inside a word; a layer of words is worth 0.376 bits per character. A Chinese character is a sign with a meaning and a memory of three characters is a phrase; a layer of words above it is worth 0.021.
* The same holds for the meaning images: at the layer that carries meaning they move prediction (0.117 bits per character on Chinese characters, E34; 0.009 on English words at a quarter of the number of signs, E57); at the letter layer they do not (0.003, E47).
* The sign system alone loses 0.48 bits. Its counts are thinner (a sign is rarer than a character), it has no page image, and cutting from left to right makes the sign at a place depend on what follows it.

## Limits

* The join is by page, because without gaps a route cannot be changed inside a page and remain a valid code; the better of the two per page, 5.376, bounds what any page-by-page join can reach. A join that sums over every way of cutting a page into signs is not tried.
* One setting of the counting rule, fixed after one development run.
* Development (second half of the development text): character system 5.221, sign system 5.722, joined 5.197. On all the development text, on which the weights were fitted: a = 0.3: 5.097, a = 0.5: 5.088, a = 0.7: 5.083, a = 0.9: 5.080.
