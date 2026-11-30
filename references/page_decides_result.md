# E49 result: the page decides

Protocol: [page_decides_protocol.md](page_decides_protocol.md), registered before the test script and before any of its faces or pages was read. Evidence: `references/evidence/e49_page_decides/result.json`. Script: `scripts/e49_page_decides.py`; the rule is `ilm/settle.py`, the slant is in `Eye.frame`. Faces: 38 Latin faces from the Google Fonts repository (file hashes in the evidence) and the 11 fresh Chinese faces of E43. Pages: 32,768 characters of English and of Chinese test text that nothing had read.

**The page decides: yes. Predictions 2 and 3 hold, so the rule replaces E45's in the reader. With every distinct form on a page given the sign that the whole page supports, the median upright Latin text face is read at 99.95% of its characters (E45's rule: 99.07%), the median italic at 99.95% (85.5%), the median of ten script and display faces at 99.94% (78.7%), and the median of eleven Chinese faces at 99.61% (96.5%). Three of five predictions fail: the slant by itself does not help every italic face, one face in one arm ends four points below its first reading, and the blackletter face predicted to defeat the rule is read at 99.96%. The slant does not go into the eye by its registered rule.**

## Arms

A: the rule of E45. B: A with the slant taken out inside the eye's frame. C: the page decides. D: C with the slant taken out. Share of the page's characters read; the shape weight is chosen on a development page as before.

| Median of | First reading | A | B | C | D |
|---|---|---|---|---|---|
| 14 upright Latin text faces | 97.0% | 99.07% | 99.11% | 99.95% | **99.95%** |
| 14 italic Latin text faces | 73.5% | 85.5% | 91.3% | 99.80% | **99.95%** |
| 10 script and display faces | 68.3% | 78.7% | 79.8% | 99.60% | **99.94%** |
| 11 Chinese faces | 96.0% | 96.5% | 96.5% | **99.61%** | 99.61% |

## Predictions

1. **Slant (B against A): fails.** 12 of 14 italic text faces are read better with the slant taken out, not all; Fira Sans Italic and Lato Italic are read worse (96.4% to 88.9%; 100.0% to 91.9%). Under E45's rule the right letter has to be among the eye's sixteen choices, and in these faces taking the slant out moves one out. The no-harm half holds: the upright Latin median moves by 0.04 points and the Chinese by 0.01 (E48's way of removing the slant cost Chinese nine points).
2. **Latin text faces (D): holds.** Upright median 99.95% (at least 99.5% predicted); italic median 99.95% (at least 99.0%); 26 of 28 read better than under A (at least 25).
3. **Chinese (C): holds.** Median 99.61% (at least 99.0%); 11 of 11 better than under A (at least 9); the lowest face 98.9%.
4. **Script and display faces, and no fall: fails.** The median of the ten is 99.94% (at least 95% predicted), which holds. But Playfair Display Italic in arm C ends 4.0 points below its first reading (31.3% to 27.3%; in arm D it is read at 99.5%). The check keeps a round only if the page as read becomes more probable; that bounds the page's probability and not the share read. No other face in either arm falls by more than a point.
5. **Predicted failure on blackletter: fails.** UnifrakturMaguntia is read at 99.96% (66.7% at first reading, 79.9% under A).

## Decisions

* **The slant goes into the eye: no** (prediction 1). With the page deciding, the slant matters on the faces whose first reading is poorest (below) and hardly elsewhere; whether it belongs in the page rule is a separate question that this test did not register.
* **The page decides: yes** (predictions 2 and 3).

## Latin text faces (upright / italic)

| Family | First reading | A | B | C | D |
|---|---|---|---|---|---|
| Crimson Text | 98.3% / 70.1% | 99.1% / 82.7% | 99.1% / 90.9% | 99.79% / 100.00% | 99.79% / 99.79% |
| PT Serif | 97.9% / 78.3% | 99.6% / 87.1% | 99.6% / 91.3% | 100.00% / 98.14% | 100.00% / 100.00% |
| IBM Plex Serif | 99.2% / 42.5% | 99.5% / 50.5% | 99.5% / 91.4% | 99.95% / 99.60% | 99.95% / 99.95% |
| Spectral | 98.0% / 72.8% | 99.1% / 85.9% | 99.1% / 91.2% | 99.79% / 100.00% | 99.79% / 99.79% |
| Fira Sans | 98.6% / 89.0% | 99.8% / 96.4% | 99.8% / 88.9% | 99.94% / 100.00% | 99.94% / 99.94% |
| Lato | 99.4% / 92.8% | 100.0% / 100.0% | 100.0% / 91.9% | 99.94% / 99.99% | 99.94% / 99.94% |
| PT Sans | 98.5% / 78.3% | 99.4% / 84.6% | 99.4% / 99.4% | 99.99% / 99.95% | 99.99% / 99.99% |
| Titillium Web | 95.7% / 75.8% | 99.0% / 85.1% | 97.4% / 97.6% | 99.99% / 99.92% | 99.99% / 100.00% |
| Courier Prime | 87.7% / 74.2% | 96.7% / 87.4% | 96.9% / 98.7% | 99.73% / 99.67% | 99.98% / 99.98% |
| IBM Plex Mono | 86.8% / 71.8% | 92.5% / 82.3% | 92.2% / 86.0% | 99.95% / 99.66% | 99.95% / 99.95% |
| Space Mono | 83.2% / 72.2% | 93.9% / 86.8% | 94.3% / 94.2% | 98.74% / 98.00% | 98.74% / 98.51% |
| Anonymous Pro | 94.0% / 78.9% | 98.8% / 88.1% | 99.1% / 98.9% | 99.97% / 99.94% | 99.97% / 99.99% |
| Old Standard | 96.1% / 44.2% | 99.4% / 57.0% | 99.4% / 86.9% | 100.00% / 98.79% | 100.00% / 99.79% |
| Playfair Display | 87.7% / 31.3% | 98.7% / 41.8% | 98.7% / 86.8% | 99.79% / 27.29% | 99.79% / 99.52% |

## Script and display faces

| Face | First reading | A | B | C | D |
|---|---|---|---|---|---|
| Patrick Hand | 79.0% | 89.2% | 89.8% | 99.99% | 99.26% |
| Indie Flower | 75.8% | 90.5% | 79.8% | 99.40% | 99.98% |
| Kalam | 72.8% | 82.1% | 94.0% | 99.94% | 99.99% |
| Caveat | 48.8% | 60.7% | 95.8% | 99.30% | 100.00% |
| Dancing Script | 18.6% | 16.6% | 68.3% | 35.68% | 99.78% |
| Special Elite | 83.4% | 86.6% | 86.2% | 100.00% | 100.00% |
| UnifrakturMaguntia | 66.7% | 79.9% | 79.9% | 99.80% | 99.96% |
| Abril Fatface | 60.2% | 68.1% | 67.8% | 97.03% | 97.94% |
| Bebas Neue | 32.0% | 44.0% | 44.0% | 62.89% | 70.30% |
| Press Start 2P | 69.9% | 77.5% | 77.5% | 99.92% | 99.92% |

* Dancing Script is a connected cursive; Kalam, Caveat, Patrick Hand and Indie Flower imitate handwriting; Special Elite is a worn typewriter; UnifrakturMaguntia is a blackletter; Press Start 2P is drawn on a coarse grid of pixels.
* Bebas Neue has capitals only. Its `A` and `a` are one picture, so one form, and a form is given one sign: 70.3%.
* Where the first reading is poorest the slant decides the outcome: Dancing Script 35.7% without it and 99.8% with it; Playfair Display Italic 27.3% and 99.5%.

## Chinese faces

| Face | Forms on the page | First reading | A | C | D |
|---|---|---|---|---|---|
| BIZUDPGothic-Regular | 1,849 | 94.4% | 96.2% | 99.65% | 99.66% |
| BIZUDPMincho-Regular | 1,850 | 96.3% | 99.1% | 99.10% | 99.04% |
| KaiseiDecol-Bold | 1,760 | 92.8% | 95.1% | 99.58% | 99.58% |
| MPLUS1Code | 1,670 | 96.2% | 95.6% | 99.69% | 99.68% |
| MPLUS2 | 1,672 | 85.3% | 88.2% | 99.05% | 99.05% |
| MochiyPopPOne-Regular | 1,905 | 84.5% | 86.1% | 99.51% | 99.51% |
| NotoSerifKR | 1,802 | 97.5% | 99.0% | 99.61% | 99.61% |
| ShipporiMinchoB1-Regular | 1,910 | 95.1% | 98.1% | 98.91% | 98.91% |
| ZenKakuGothicAntique-Regular | 1,755 | 96.4% | 97.4% | 99.70% | 99.67% |
| ZenKakuGothicNew-Bold | 1,755 | 96.4% | 96.7% | 99.71% | 99.71% |
| ZenMaruGothic-Bold | 1,755 | 96.0% | 96.5% | 99.69% | 99.69% |

## The parts, removed one at a time from D (reported; no prediction)

| Median of | D | without both sides | without once | without any sign | without one sign per form |
|---|---|---|---|---|---|
| 14 upright Latin text faces | 99.95% | 99.98% | 99.92% | 99.69% | 99.69% |
| 14 italic Latin text faces | 99.95% | 99.98% | 99.92% | 89.79% | 99.70% |
| 10 script and display faces | 99.94% | 98.22% | 99.92% | 73.83% | 99.50% |
| 11 Chinese faces | 99.61% | 99.45% | 99.59% | 97.63% | 99.49% |

* **Any sign** is the part that matters most: without it a letter drawn in a way the reader has never seen cannot be named.
* **Both sides** matters on the hard faces (script and display), not on text faces.
* **One sign per form** is worth a quarter of a point on text faces.
* **Once** changes the medians little; it was added for pages that repeat a name, and on this page its effect is small.

## Cost

Median CPU-seconds per Latin face, for a page of 32,768 characters: 3.0 for the first reading, 1.7 for three rounds of E45's rule, 3.3 for the page deciding. Chinese (22,298 signs): 34, 23 and 46. No gradient step anywhere.

## Disclosures

* The rule was developed on the 17 Latin faces of E47, two other pages of the English test text and seven earlier Chinese faces, as the protocol states. Of those seven, five had finished at registration.
* The two halves of the test ran as two processes that saved to one file, and the Chinese process overwrote the records of 26 Latin faces that had already been computed and logged. The save was changed to merge with the file on disk, and the same script recomputed those faces. The computation is deterministic and the recomputed figures are identical to the logged ones (`data/e49/latin_first_run.log`, checked for every face).
* Forms are distinct pictures: characters a face draws identically are one form. In the Latin faces this merges only look-alikes from other alphabets and, in Bebas Neue, the two cases.

## What this shows

* A reader that knows one printed example of each sign can read a face it has never seen, including a connected cursive and a blackletter, with nothing trained and no example of the face, by working out each unfamiliar form from the text around its occurrences. That is how a person reads an unfamiliar hand.
* The eye proposes; the page decides. Sixteen candidates from shape were a limit that context could not pass, and removing that limit is most of the gain.
* What remains: a face with one picture for two signs; faces the eye cannot begin to read (two of the earlier Chinese display faces stayed at 27% and 62% in development); and the page must be cut into cells, one sign each.
