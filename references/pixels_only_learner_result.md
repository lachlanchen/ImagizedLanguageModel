# E59: a language learned from page images alone (result)

**The language is learned from page images alone. Given 1.04 million characters of English as lines of print in one face it had never seen, and no character code, alphabet, example letter or word list, the learner found its own signs and words and, with its two layers, read unseen text at 2.087 bits per character in a serif face and 2.094 in a sans face; the same learner given the characters scored 2.064 and 2.064. 4 of 5 registered predictions hold.**

[Protocol](pixels_only_learner_protocol.md) · [frozen result](evidence/e59_pixels_only_learner/result.json) · code `scripts/e59_pixels_only_learner.py` · theory `formal/ilm_theory/IlmTheory/Layers.lean` (signs without names)

| Face | pieces of ink | forms | cut in two | purity | own reading: signs alone | two layers | with the table | given the text: letters alone | two layers | loss |
|---|---|---|---|---|---|---|---|---|---|---|
| Piazzolla (serif) | 807,260 | 560 | 228 | 99.77% | 2.353 | **2.087** | 2.213 | 2.323 | **2.064** | +0.023 |
| Wix Madefor Text (sans) | 820,324 | 263 | 106 | 99.71% | 2.340 | **2.094** | 2.111 | 2.323 | **2.064** | +0.030 |

Bits per character on 130,758 characters of the test text (2,098 lines). "Own reading" is what the learner's joined model gives to its own stream of signs and gaps, over the true number of characters. "With the table" adds the bits needed to turn its signs back into the true characters by a table counted on the training lines (0.125 and 0.017 bits per character); that sum is a code for the text itself. Labels are used for these measures only.

The learner found 25,821 word gaps in the serif test lines where there are 25,489, and 25,043 of 25,489 in the sans. 0.03% and 0.02% of the test pieces matched no form. Its words: 20,601 and 21,581 distinct, against 19,812 in the text; 9.4% and 10.3% of test words new to it, against 9.2%.

## Predictions, as registered

1. **The alphabet is found (purity at least 99%):** **holds**, 99.77% and 99.71%.
2. **Learning from images loses little (own reading within 0.10 bits of the learner given the text):** **holds**, 0.023 and 0.030.
3. **With the table, within 0.30:** **holds**, 0.148 and 0.047.
4. **Two layers help a learner that was given neither (at least 0.08):** **holds**, 0.266 and 0.245.
5. **The serif face loses more than the sans:** **fails**.

## Decision

* **The language is learned from page images alone** (predictions 1, 2 and 4 in both faces): **yes**.

## Reading

* Nothing the learner counts was named for it. Its forms are piles of pieces of ink that look alike; its words are the piles between wide gaps. `Layers.estimate_does_not_depend_on_names` says why that is enough: counts do not depend on what signs are called. Where one character fell into several forms the measure is, if anything, against the learner (`Layers.finer_signs_cost_no_less`).
* The word layer is as useful to a learner that found its own letters as to one that was given them.
* What learning from images costs is mostly the table: where one form is two characters (a straight quote and an apostrophe, a capital I and a small l in a sans face) the learner's own reading cannot tell them apart, and the table pays for it.

## Limits

* One face per learner, one size, clean level lines with the baseline given. Finding lines on a page and reading other faces are E53 to E56's work, and joining them to this learner is not done.
* English, which marks its words with gaps.
* Before the test, the script was run once on a face read in earlier tests with 32,768 training characters, to see that it ran; that run read the first 16,384 characters of the test text. Nothing was changed after it.
* The learner predicts; it is not shown to understand.

## Chinese, in cells (descriptive; not part of the registered test)

Where each character stands in its own cell, a character drawn alone is always the same picture, so a learner with no codes has the pictures themselves as its signs, and `Layers.estimate_does_not_depend_on_names` says it learns what a learner given the codes learns, except where two characters are one picture. Counted on the Chinese training text (2²³ characters) in the reader's print: 9,851 characters, 9,301 distinct pictures; 37 pictures are shared by 587 characters (eleven kinds of space with no ink, Latin and Cyrillic letters that are drawn alike, Kangxi radicals and the characters they duplicate, and characters the face has no drawing for). 6.1% of the training text and 5.1% of the test text are such characters ([counts](evidence/e59_pixels_only_learner/chinese_cells.json)). Chinese lines that are not cut into cells, and Chinese in several faces at once without codes, are not tested.
