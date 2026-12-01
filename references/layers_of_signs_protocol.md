# E57: layers of signs — words over letters (registered protocol)

Registered 1 December 2026, before the test split was scored by any model with a word layer and before the test script was written.

## Observed failure

In [E47](english_reading_result.md) the model built for Chinese was given English unchanged. Its count memory looks three signs back; three Chinese characters are a phrase, three letters are part of a word. The image of the page, which lowers the loss by 0.117 bits per character in Chinese ([E34](page_image_result.md)), gave 0.003 in English, and that test failed: a letter has no subject. The meaning of written English sits one layer up, in what stands between two gaps.

## The one change

A second layer of the same model. Nothing new is learned by gradient and no part is tuned by hand beyond one share.

* **Signs of the upper layer.** A word is what stands between two spaces (a line break stands between spaces in this text and is a word of its own; so is the empty string between two spaces). On a page of print these are the groups of glyphs between word gaps, which the reader already finds ([E54](line_cuts_result.md)).
* **The same count system, counted in words.** `ilm.reader.Reader.build` is run on the training text as a sequence of word numbers: counts of orders one to four, page cache, induction, copy memory, weights by EM on development text. A page is 64 words. A word not in the training text has one number of its own in histories.
* **Two routes to a word, joined.** The word route gives the word's probability *P*<sub>word</sub> (zero for a word never seen). The letter route is the registered system of E47 (`models/reader_en`), unchanged, and gives the product *P*<sub>letters</sub> of the probabilities of the word's characters and of the gap that ends it. The joined probability is (1 − *a*) *P*<sub>word</sub> + *a* *P*<sub>letters</sub>. It is a model of letters (`Layers.joined_letter_by_letter`, `Layers.letters_multiply_to_the_word`), within log(1/*a*) of the letter route and log(1/(1 − *a*)) of the word route on every word (`Layers.joined_within_letters`, `Layers.joined_within_words`), so its loss is in bits per character and is comparable with every earlier number.
* **Meaning images at the word layer.** As in E34 with words for characters: each of the 4,096 most frequent words has an image over those words (the log of how much more often each follows it 4 to 64 words later than it occurs at all); the image of a page is the sum of the images of its words (`Layers.fit_of_superposition`, `Layers.page_image_any_order`); the word route's prediction is tilted by the fit (`Layers.tilts_superpose`). The strength of the tilt is chosen on development text among 0.5, 1, 2, 4, and the image is kept only if it helps there.

## Development (disclosed; not evidence)

The word system's weights were fitted on the first half of the validation text and everything below was measured on the second half (570,812 characters, 107,904 words, 3.3% of them never seen in training).

| | bits per character |
|---|---|
| Letters (counts, cache, induction) | 2.474 |
| Letters with the copy memory (the system of E47) | 2.126 |
| Words (counts, cache, induction) joined with letters, *a* = 0.1 | 1.747 |
| Words with the copy memory as well, joined | 1.746 |
| The same with meaning images over the page's words | 1.739 |

Shares of 0.05, 0.1 and 0.2 for the letter route differ by 0.004 bits. The word-layer copy memory lowers the word route's loss by 0.005 bits per word; in the letter layer the copy memory is worth 0.35 bits per character. The meaning images lower the word route's loss on known words from 8.260 to 8.220 bits per word. On an earlier slice (the first 262,144 characters of the validation text) words by the count memory alone, without cache or induction, joined at 1.773.

## Material

* **Training text:** WikiText-2 (raw) train, 10,892,990 characters, 2,075,727 words, 76,618 distinct.
* **Development text:** the validation split, all of it, for the word system's weights, the strength of the tilt and the share *a* (among 0.05, 0.1, 0.2).
* **Test text:** the test split, 1,285,622 characters. No model with a word layer has scored it. The letter route's bits on it are those registered in E47.
* **Scored:** every word that is a target of the word system and whose characters and closing gap are all targets of the letter system. Bits per character are total bits over total characters of those words, gaps included. Intervals: 95% bootstrap over pages of 64 words of the paired difference.

## Predictions, fixed now

1. **Two layers read better than one:** letters and words joined score at most 1.80 bits per character on the test text, and at least 0.30 below the letter system on the same words (interval below zero).
2. **Copying belongs to the lower layer:** at the word layer the copy memory lowers the joined loss by less than 0.005 bits per character; at the letter layer it is worth 0.35.
3. **Meaning is at the word layer:** the meaning images lower the joined loss by at least 0.004 bits per character with the interval below zero. That is more than the 0.003 the same images gave at the letter layer in E47, and far less than the 0.117 at the character layer in Chinese.
4. **A predicted shortfall:** on words never seen in training the joined model is worse than the letter system alone, by about log<sub>2</sub>(1/*a*) bits per word.
5. **Control:** with the images shuffled among the 4,096 words (each word given another's, by a fixed permutation), the tilt at the chosen strength and with the same weights gains nothing (the joined loss is not below that without a tilt).

## Decisions

* **English has its meaning one layer above the letter** if predictions 1 and 3 hold.
* **The page image is worth keeping at the word layer** if prediction 3 holds and its gain is at least 0.004 bits per character.

## What this is not

The words here are cut at the spaces of the text, not found on page images; reading them from images is E54's work and joining the two is a later test. No comparison with a network trained by gradient descent is made here. The model predicts; nothing in this test shows that it understands what it reads.

## Resources

CPU only, one process, under 6 GB. No training by gradient.
