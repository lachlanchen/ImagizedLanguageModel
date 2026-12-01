# E64: many counted views, mixed by units that learn while they read (registered protocol)

Registered 1 December 2026, before the test script was written and before the model named here had read any of the three test texts.

## Observed

The count system of this project joins its parts (counts of four orders, cache, copy memory, page image) with fixed shares, and treats two contexts as alike only when they are identical. The [first-principles note](first_principles_of_efficient_language_learning.md) (section 5, item 4) names the alternative: many cheap views of the context, each a count table, joined by units that learn locally and in one pass. A standard compressor of that family (`zpaq` 7.15, method 5, the test text coded after the training text) reads our English test text at 1.567 bits per character against 1.769 for our two-layer count system ([E57](layers_of_signs_result.md)), and the held-back slice of MiniMind's text at 4.055 against 4.508.

## The learner

`ilm/mixer.py`, class `Mixer`. Nothing is fitted beforehand; every number in it is learned during one pass over the text, each sign predicted before it is learned from.

* **A sign is a path.** The signs are the leaves of a binary tree. Predicting a sign is answering the yes/no questions on its path. The tree is built so that signs that keep the same company share a branch and frequent signs have short paths (`neighbour_vectors`, `tree_by_likeness`: what stands before and after each sign is counted once over the training text and folded to 128 numbers; each group of signs is laid along its main direction and cut where its mass halves).
* **Views.** A view is one way of looking at the history: the last k signs; signs with some skipped; the word so far and the words before it (English); the content signs last met (all but the 200 most frequent), each alone and each together with the last sign (Chinese); the passage being read, so that the counts are of this passage only, at two scales (up to the last line end; the current stretch of 4,096 signs); the longest stretch met before. For each question each view keeps one cell for its context: a check byte and two small counts, the count of the other answer halved when it exceeds two.
* **Units.** Each view has a unit: by its own pair of counts it decides how far to follow the estimate it refines (the views of the last k signs form a chain, each refining the one before; the other views refine the view of the last two signs) and what to add. Three units join all views in the exponent, each choosing its weights by a different small context (the question; how many chain views have met their context and how long the match is; a class of the last sign), a fourth joins the three, and two tables correct the result by what it has been worth. After each answer every unit moves its own weights one small step down its own loss. Nothing is propagated backward. The mathematics is in `formal/ilm_theory/IlmTheory/Mixer.lean`.

**Settings, fixed here.** All texts: 2²⁴ cells per view, counts up to 30, steps 0.002 (joining units) and 0.004 (view units), passage views and stretch views as listed, the code by company.
*Chinese (both texts):* the last 1 to 5 signs; skips (2), (3), (2, 3), (1, 3); eight content signs alone and eight with the last sign, the newest two places back; passage and stretch views: what stands in it, what followed the last sign in it, what followed the last two; match from 4 signs; 2²⁶ cells for the views of the last three signs or more and for views of two things at once (a content sign or a passage together with earlier signs).
*English:* the last 1 to 8 characters; skips (2), (3), (2, 3), (1, 3), (1, 2, 4); the word so far, with the word before, with the two before; passage and stretch views: what stands in it, what followed the last character in it, the words in it that begin like the word so far; match from 8 characters.

## Material

| Text | Read first, once | Then read and scored |
|---|---|---|
| English | the training split, 10,892,990 characters | the test split, 1,285,622 characters |
| Chinese Wikipedia | `train.npy`, 8,388,609 characters | `test.npy`, 262,145 characters |
| MiniMind's text | `train.txt`, 8,388,606 characters (the first 48 MB of its pretraining file) | `test_own.txt`, 262,145 characters from byte 1,100,000,000 on |

The development texts are not read. Bits per character are the model's total bits for the test text over its number of characters. Differences between arms come with 95% intervals by resampling blocks of 512 characters.

## Development (disclosed; not evidence)

On the first 262,144 characters of each development text, after the same training text, with the settings above:

| Text | This learner | Our count system | Reference compressor |
|---|---|---|---|
| English | 1.561 | about 1.75 | 1.612 |
| Chinese Wikipedia | 4.863 | 5.103 | 5.117 |
| MiniMind's text | 3.990 | 4.188 | 4.400 |

Along the way, each on development text: fading the count of the other answer, 1.844 to 1.729 (English, two million training characters); the code by company against the code by frequency, 5.094 to 5.057 (Chinese Wikipedia) and 4.305 to 4.272 (MiniMind's text); the code built from the glyph's shape alone, 5.070; content signs, 4.272 to 4.133; passage views, 4.133 to 3.996 and, at two million characters of Chinese Wikipedia, 5.380 to 5.176. Tried and not kept: long words last met as views (English), more passage views, coarse classes of earlier characters as contexts. On MiniMind's text the learner loses 0.19 bits per character per doubling of training text at 8 million characters, the reference 0.12.

Frozen at the end of the training text, the learner reads MiniMind's development text at 4.415 against 3.990: much of its quality there is what it learns while reading. On Chinese Wikipedia the code by company and glyph shape together reads 4.859 against 4.863 for company alone.

Where MiniMind is ahead (`scripts/dev_what_counting_misses.py`, 131,072 development characters; evidence in `evidence/minimind_baseline/what_counting_misses*.json`): MiniMind 2.850 bits per character; the learner 4.107 without passage views and 3.961 with them. In the first 16 characters of a passage the two are level (3.63 and 3.81); from 64 characters in, MiniMind reads at 2.72 and the learner at 4.03. The gap is use of the passage so far: tokens that already stand in the passage (3.17 against 2.10) and content the passage implies but has not yet said (4.47 against 3.33). Where the learner is sure (a tenth of the text, 0.21 bits per character) MiniMind is not (2.21). Joined with one fixed share for the learner (0.05, 0.1, 0.2, 0.3 and 0.5 were tried; 0.2 was best), the two read at 2.578.

## Predictions, fixed now

1. **English:** below the two-layer count system (1.769) by at least 0.15, and below the reference (1.567).
2. **Chinese Wikipedia:** below the count system (5.405) by at least 0.15, and below the reference, measured in the test on the same text.
3. **MiniMind's text:** below the count system (4.508) by at least 0.15, and below the reference (4.055).
4. **Likeness in the code:** on both Chinese texts the code by company reads at least 0.02 below the code by frequency (same views), interval below zero.
5. **Likeness from the image alone:** on Chinese Wikipedia a code built only from the shape of each character's glyph (its 32 by 32 picture, 64 main directions) and its frequency reads below the code by frequency, interval below zero.
6. **The passage:** without the passage and stretch views the learner is at least 0.10 worse on both Chinese texts.
7. **Learning while reading:** the same model with everything frozen at the end of the training text (its passage and match views still see the test passage) is worse on all three texts.
8. **Cost:** every full pass, training and test text together, takes under 15 CPU-minutes on one core.
9. **Not the baseline's quality:** on MiniMind's text the learner is still at least 1.0 bits per character above MiniMind (2.335), which was trained on that text and on fifty times more of the file.
10. **Yet it adds to the baseline on the baseline's own text:** MiniMind and the learner joined with the learner's share fixed at 0.2 read `test_own.txt` at least 0.10 bits per character below MiniMind alone.

## Arms

For each text: the learner as set; frozen after the training text; code by frequency; without passage and stretch views. Chinese Wikipedia also: code by glyph shape; code by company and shape together (reported, no prediction). Chinese texts also: without content-sign views (reported, no prediction). The reference compressor on each test text. For prediction 10: MiniMind2-Small as released, scored in windows of 512 tokens as in the baseline note; a token's bits under the learner are the bits of its characters.

## Decision

* **The view mixer replaces the count system as this project's cheap learner** if predictions 1, 2 and 3 hold.
* **A sign's image carries likeness that prediction can use** if prediction 5 holds.

## What this is not

Not a learner at the baseline's quality: prediction 9 says so in advance. Every part is a known device of statistical data compression (context mixing, indirect counts, match models); what is ours is the signs as units, the code by likeness and by glyph shape, the content-sign and passage views, and the proofs. The model predicts; it is not shown to understand.

## Resources

CPU only, one process per arm, under 8 GB each.
