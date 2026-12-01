# E57: layers of signs — words over letters (result)

**English has its meaning one layer above the letter, and the model reads it there. The same count system, built over words (what stands between two gaps) and joined word by word with the registered letter system, scores 1.779 bits per character on the test text against 2.155 for letters alone: 0.376 bits better [0.373, 0.379]. With meaning images superposed over the words of the page it scores 1.769. All five registered predictions hold. Nothing is trained by gradient; the whole run (two word systems built, development and test text scored) took 18 minutes on two CPU threads shared with other jobs.**

[Protocol](layers_of_signs_protocol.md) · [frozen result](evidence/e57_layers_of_signs/result.json) · sums per page `evidence/e57_layers_of_signs/pages.npz` · code `scripts/e57_layers_of_signs.py` · theory `formal/ilm_theory/IlmTheory/Layers.lean`

## The test text

1,285,562 characters, 244,092 words in 3,814 pages of 64 words; 4.0% of the words never occur in the training text (2,075,727 words, 76,618 distinct). The share of the letter route, chosen on development text, is *a* = 0.1.

| | bits per character | against letters alone |
|---|---|---|
| Letters: counts, cache, induction | 2.505 | |
| Letters with the copy memory (the system of E47) | 2.155 | |
| Words (counts, cache, induction) joined with letters | 1.779 | |
| Words with the copy memory as well, joined | **1.779** | -0.3760 [-0.3788, -0.3731] |
| The same with meaning images over the page's words | **1.769** | -0.3855 [-0.3884, -0.3826] |
| Control: the images shuffled among words | 1.812 | |

Intervals are 95% bootstrap intervals over pages of the paired difference.

| Difference (bits per character) | |
|---|---|
| Meaning images at the word layer | -0.0095 [-0.0099, -0.0090] |
| Shuffled images | +0.0330 [+0.0323, +0.0336] |
| Copy memory at the word layer | -0.0007 [-0.0009, -0.0005] |
| Copy memory at the letter layer | -0.3505 [-0.3544, -0.3467] |

Per word: the word route gives a known word 8.12 bits (8.06 with the images), the letter route 10.34. The word route is the better of the two on 72% of words. A word never seen costs the letter route 35.4 bits and the joined model 38.7.

## Predictions, as registered

1. **Two layers read better than one** (at most 1.80; at least 0.30 below letters; interval below zero): **holds**, 1.779 and 0.376.
2. **Copying belongs to the lower layer** (less than 0.005 at the word layer): **holds**, 0.0007 at the word layer and 0.350 at the letter layer.
3. **Meaning is at the word layer** (at least 0.004 with the interval below zero): **holds**, 0.0095. The same images at the letter layer gave 0.003 in E47; at the character layer in Chinese, 0.117 (E34).
4. **A predicted shortfall, new words:** **holds**; the joined model pays 3.32 bits more per new word than the letter system, which is log2(1/0.1).
5. **Control, shuffled images gain nothing:** **holds**; they lose 0.033 bits.

## Decisions

* **English has its meaning one layer above the letter:** yes.
* **The page image is worth keeping at the word layer:** yes, by the registered bar; the gain is 0.0095 bits per character.

## Reading

* **Where the layer is matters more than what is added to it.** Going from letters to letters and words is worth 0.38 bits per character. Every other part tried in English is far smaller: the copy memory at the word layer 0.0007, the meaning images 0.0095.
* **Copying and counting change places between layers.** At the letter layer the copy memory is worth 0.35 bits, because copying a stretch of letters is what knowing a word amounts to. Once words are signs, a count of words has done that work.
* **The meaning image is small in English at this size.** 0.0095 bits per character is 0.050 bits per word. Chinese at four times the number of signs gained 0.117 per character. The image is counted from 2.1 million words into a table of 4,096 by 4,096 cells, and only the 4,096 most frequent words can be called for; words about a subject are mostly rarer than that.
* **What it costs.** A word never seen is charged log2(1/*a*) = 3.3 bits for having tried the word route first. A share that follows the context would recover part of it; that was not registered and is not done here.

## Limits

* The run wrote the bits of every word (16 MB); the repository keeps their sums over each page of 64 words, from which the intervals are computed, and the script now writes those. The totals were checked against the frozen result.
* One language and one text. The words are cut at the spaces of the text; reading them off a page image and joining that with this model is a later test.
* The letter system sees 64 characters; the word system sees 64 words, some of which lie before the letter system's window. Each layer has a page of 64 of its own signs.
* The model predicts. Nothing here shows that it understands what it reads.
* Development numbers (validation text): counts 1.740, copy 1.739, image 1.731, shuffled 1.775 bits per character at *a* = 0.1.
