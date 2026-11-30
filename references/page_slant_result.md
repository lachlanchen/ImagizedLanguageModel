# E48 result: the page's own slant

Protocol: [page_slant_protocol.md](page_slant_protocol.md), registered before the code. Evidence: `references/evidence/e48_page_slant/result.json`. Script: `scripts/e48_page_slant.py`. Before the run the measuring function was checked on 54 letters of one upright and one italic face (measured −0.156 against a stated −0.166); nothing was changed afterwards.

**The decision fails: the slant is not taken out by this method. Three of the four predictions fail. The measurement works (one number from the ink, no label, within 0.03 of the stated slant for 16 of 17 faces) and removing it helps every italic face, but the italic median reaches 90.2% where 95% was predicted, and the way the cells were sheared back does harm to Chinese pages (median 98.3% to 89.0%). The harm has a plain cause, found afterwards: the step that re-centres each cell on its ink moves full-width punctuation, which sits to one side of its cell.**

## The measurement

| Face | Stated by the font file | Measured from the page |
|---|---|---|
| Caladea Italic | −0.158 | −0.147 |
| Carlito Italic | −0.123 | −0.122 |
| Inter Italic | −0.166 | −0.152 |
| Latin Modern Roman Italic | −0.250 | −0.165 |
| 13 upright Latin faces | 0 | −0.001 to +0.031 |
| 11 upright Chinese faces | 0 | −0.003 to +0.012 |

* **Prediction 1** (within 0.05 for every Latin face): **fails** on one face. Latin Modern Roman Italic is measured at −0.165 where the file states −0.250. Its letters are drawn differently from upright ones, so their ink does not lean as far as their stems. The other sixteen are within 0.031.

## Reading

Share of characters read after getting used to the page (the rule of E45), as before and with the slant removed.

| Face | As before | Slant removed |
|---|---|---|
| Caladea Italic | 88.0% | 90.0% |
| Carlito Italic | 98.8% | 99.4% |
| Inter Italic | 84.7% | 90.3% |
| Latin Modern Roman Italic | 61.2% | 87.1% |
| **Median of 4 italic faces** | 86.3% | **90.2%** |
| Median of 13 upright Latin faces | 97.5% | 97.5% |
| **Median of 11 fresh Chinese faces** | 98.3% | **89.0%** |

Before any context the gain is larger: the eye alone names 45% of Caladea Italic's characters as before and 79% with the slant removed; 61% and 83% for Inter Italic; 15% and 64% for Latin Modern Roman Italic.

* **Prediction 2** (all four italics better, median at least 95%): all four are better; the median is 90.2%. **Fails.**
* **Prediction 3** (Latin Modern Roman Italic stays below 95%): **holds**, 87.1%.
* **Prediction 4** (no harm: upright Latin and Chinese medians move by less than 0.3 points): Latin holds (0.0). Chinese **fails**: ten of eleven faces fall, most by about ten points.

## Decision

* **The eye takes the page's slant out: no.**

## Why, found afterwards (analysis, not registered)

* **The Chinese harm is the re-centring, not the slant.** The slants measured on the Chinese faces are at most 0.012, and the eye's candidates for ordinary characters are the same with and without the shear (97.1% and 97.2% first choices on 4,000 characters of one face). But the method re-centred each sheared cell on its ink. A full-width comma or full stop sits in the lower left of its cell, and its place is how the eye tells it from a small circle or an apostrophe. Centred, the comma falls from second among the eye's choices to twentieth and the full stop from tenth to thirty-second, both out of the sixteen that context can choose from. Commas and full stops are a tenth of a Chinese page.
* **What still fails in italics is not slant.** In Inter Italic every remaining error but a handful is one letter: its `a` is drawn with one storey, like a handwritten `a`, and the reader's own example has two. The right letter is not among the eye's sixteen choices, so no amount of context can pick it. The same holds for `g` in most upright faces (the reader's example has two storeys; most faces draw one).
* **Getting used to the page makes some errors of its own.** On the test page, which is about the poet Du Fu, the rule of E45 turns every `F` into `P` in every face: it weighs only what comes before a letter, a capital at the start of a word has little before it, and the bias is counted at every one of 104 occurrences.

## What follows

[E49](page_decides_protocol.md) changes how the slant is taken out (inside the eye's frame, so the image is sampled once, nothing is re-centred, and an upright page is untouched by construction) and how the page is used (both sides of each sign, each distinct context once, any sign allowed, no two forms the same sign), and tests each change on faces never scored.
