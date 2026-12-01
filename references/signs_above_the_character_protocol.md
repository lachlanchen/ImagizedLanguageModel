# E58: the layer above the character in Chinese (registered protocol)

Registered 1 December 2026, before the test text was scored by any model with a layer above the character and before the test script was written.

## Observed

In [E57](layers_of_signs_result.md) a layer of words over the letters lowered the loss on English by 0.376 bits per character. The claim behind it is about where a script puts meaning: the English letter carries none, the word does. A Chinese character is already a sign with a meaning, and the count memory's three characters are a phrase. If the claim is right, a layer above the character should add little.

## The one change

* **Signs of the upper layer, found by counting.** Chinese has no gaps. Two neighbouring signs become one sign of the next layer if they stand together at least 16 times in the training text and at least 16 times as often as their own frequencies give by chance (pointwise mutual information of 4 bits or more). This is done twice, so a sign is one to four characters. On a text the pairs are joined from left to right (of a run of joinable pairs the first, third, and so on), inside each page of 64 characters.
* **The same count system over those signs** (`ilm.reader.Reader.build`: counts of orders one to four, cache, induction, copy memory, weights by EM on development text).
* **Joined page by page.** With no gap to say where a sign ends, a letter-by-letter route cannot be switched to inside a page and stay a valid code. So the join is by page: *P*(page) = (1 − *a*) *P*<sub>signs</sub> + *a* *P*<sub>characters</sub>, where the character route is the committed model `models/reader_zh` (counts, page image, copy memory), unchanged. The share *a* is chosen on development text among 0.3, 0.5, 0.7, 0.9.

## Development (disclosed; not evidence)

One setting was tried (the one above). 35,369 signs of two to four characters were found in 2²³ training characters (中国, 使用, 政府, 文化, 研究, and groups of digits); 65% of the training text lies inside them. With the sign system's weights fitted on the first half of the development text and measured on the second (131,008 characters): character system 5.221 bits per character, sign system alone 5.722, joined 5.197 at *a* = 0.7 (5.202 at 0.5); the better of the two on each page, which is not a model, 5.187.

## Material

Training: the first 2²³ characters of the Chinese training text. Development: the development text, all of it, for the weights and the share. Test: the test text, in pages of 64 characters; pages whose signs are all scored by the sign system. Intervals: 95% bootstrap over pages of the paired difference.

## Predictions, fixed now

1. **The sign system alone is worse than the character system**, by at least 0.3 bits per character.
2. **Joined, the layer helps a little:** between 0.01 and 0.06 bits per character below the character system, with the interval below zero.
3. **Far less than in English:** the gain is less than a fifth of the 0.376 bits of E57.
4. **The signs are common:** at least 60% of the test text lies inside signs of two or more characters.

## Decision

* **In Chinese the character is the layer that carries meaning** if predictions 2 and 3 hold: a layer above it is real but small, where in English the layer above the letter is most of what the model knows.

## What this is not

A join inside the page (summing over every way of cutting the page into signs) is not tried and could gain more. One setting of the counting rule is tested. The sign system has no page image of its own.

## Resources

CPU only, one process, under 8 GB. No training by gradient.
