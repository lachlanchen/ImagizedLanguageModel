# E38: do meaning images compose? (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Question

If the meaning of a character is an image, the meaning of a word should be made from the images of its characters. The simplest way to make it is to add them, which is the superposition of `formal/ilm_theory/IlmTheory/Associative.lean`. Does the sum of two characters' meaning images predict the meaning image of the two-character word they form, when everything is built by counting and nothing is fitted?

## Material

The 2²³ training characters of Chinese Wikipedia. No test text is used and no parameter is fitted, so there is no split.

* **Character images:** as in [E25](meaning_in_shape_result.md): positive pointwise mutual information with the 1,024 most frequent characters within two positions (`ilm/meaning_image.py`).
* **Words:** every pair of adjacent Chinese characters (U+4E00–U+9FFF) that occurs at least 100 times and whose two characters are attracted to each other by at least 3 bits of pointwise mutual information. Both thresholds are fixed here. The text has no word boundaries; this rule stands in for them.
* **Word image:** the same measure for the pair as a unit: association with the anchors in the two positions before it and the two after it.
* **Leave-out:** when the word is *ab*, the image of *a* is rebuilt without its occurrences before *b*, and the image of *b* without its occurrences after *a*. The parts therefore never saw the word.

## Compositions compared

1. **Sum:** the two characters' images, each scaled to unit length, added. This is the registered composition.
2. **First character alone; second character alone.**
3. **Product** (secondary): the element-wise product of the two images.
4. **Mismatched** (control): the sum for another word's characters, paired by a fixed seed.

## Endpoints

For each word, every word image is ranked by cosine similarity to the composed image.
1. Share of words whose own image is ranked first, and within the first ten, for each composition; chance is one in the number of words.
2. Mean cosine between composed and own image.
3. The paired difference in first-rank share between the sum and the better single character (bootstrap over words).
4. Descriptive: the twenty words composed best and the twenty composed worst.

## Decision

* **Meaning images compose by addition** if the sum ranks the right word first more often than the better single character, with the interval of the paired difference above zero.
* If the product does better than the sum, that is reported; the registered composition stays the sum.

## Prediction, fixed now

They compose: the sum is first for more than twice as many words as the better single character, and for more than a thousand times chance.

## Resources

CPU only, one thread, 3 GB, 10 minutes.
