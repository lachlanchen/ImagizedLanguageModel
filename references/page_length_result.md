# E50 result: how much page does the reader need?

Protocol: [page_length_protocol.md](page_length_protocol.md), registered before the test script and before any of its faces or passages was read. Evidence: `references/evidence/e50_page_length/result.json`. Script: `scripts/e50_page_length.py`. 42 faces from the Google Fonts repository that nothing had opened (28 text faces, upright and italic; 14 script and display faces; file hashes in the evidence), eight passages of English test text that nothing had read, pages of 64 to 2,048 characters: 2,016 pages. The weight of shape was fixed, so no page of any face was ever labelled.

**All five predictions hold and both decisions hold. One line is enough. On a page of 64 characters in a text face it has never seen, the reader reads a median of 100% and a mean of 99.3% of the characters, and 91% of such pages at 98% or better; at four lines (256 characters) 95% of pages, at sixteen lines every page. The slant belongs in the page rule: at four lines the italic faces are read at a mean of 99.5% with it and 93.2% without. Script and display faces need more page: a median of 89.2% from one line, 98.6% from four, 99.0% from sixteen.**

## Text faces (28 faces, 224 pages at each length), with the slant taken out

Characters on the page:

| | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| First reading, mean | 93.3% | 93.2% | 93.4% | 93.3% | 93.1% | 93.1% |
| After the page decides, median | 100.00% | 100.00% | 100.00% | 99.75% | 99.88% | 99.94% |
| After, mean | 99.3% | 99.4% | 99.5% | 99.5% | 99.7% | 99.7% |
| Pages read at 98% or more | 91% | 92% | 95% | 97% | 100% | 100% |

## The slant (mean share read)

| | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Upright, without | 99.7% | 99.4% | 99.5% | 99.5% | 99.6% | 99.7% |
| Upright, with | 99.7% | 99.4% | 99.5% | 99.5% | 99.6% | 99.7% |
| Italic, without | 87.5% | 91.9% | 93.2% | 94.5% | 94.3% | 94.5% |
| Italic, with | 98.8% | 99.4% | 99.5% | 99.6% | 99.7% | 99.7% |

## Script and display faces (14 faces, 112 pages at each length), with the slant taken out

| | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| First reading, mean | 58.9% | 58.3% | 58.5% | 58.4% | 58.4% | 58.2% |
| After the page decides, median | 89.2% | 96.2% | 98.6% | 98.8% | 99.0% | 99.4% |
| After, mean | 73.6% | 81.2% | 88.0% | 90.8% | 95.7% | 97.3% |
| Pages read at 98% or more | 28% | 47% | 59% | 66% | 79% | 84% |
| After, mean, without the slant | 62.6% | 70.8% | 74.3% | 79.7% | 81.1% | 82.0% |

Median over the eight passages, by face:

| Face | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Pacifico | 92.5% | 95.7% | 98.0% | 98.3% | 99.2% | 99.3% |
| Great Vibes | 53.8% | 70.9% | 98.6% | 96.2% | 97.9% | 98.6% |
| Satisfy | 94.3% | 98.6% | 99.0% | 99.1% | 99.1% | 99.7% |
| Sacramento | 41.8% | 63.9% | 85.4% | 96.2% | 97.8% | 97.9% |
| Shadows Into Light | 74.8% | 99.5% | 99.3% | 98.9% | 99.1% | 99.4% |
| Permanent Marker | 41.5% | 37.2% | 38.5% | 98.3% | 98.7% | 99.3% |
| Gloria Hallelujah | 97.2% | 98.6% | 99.5% | 99.4% | 99.7% | 99.7% |
| Homemade Apple | 30.1% | 34.0% | 43.9% | 63.7% | 96.1% | 97.1% |
| Cutive Mono | 100.0% | 99.5% | 99.5% | 99.6% | 99.9% | 100.0% |
| UnifrakturCook | 88.4% | 94.3% | 98.1% | 98.8% | 98.8% | 99.6% |
| Pirata One | 44.7% | 75.3% | 73.0% | 48.3% | 96.6% | 94.4% |
| Lobster | 95.3% | 97.6% | 98.6% | 99.0% | 99.6% | 99.8% |
| Righteous | 99.1% | 100.0% | 99.5% | 99.5% | 99.6% | 99.8% |
| VT323 | 100.0% | 100.0% | 99.5% | 99.6% | 99.5% | 99.6% |

## Predictions

1. **Four lines** (text faces at 256 characters: median at least 99%, at least 90% of pages at 98% or more): **holds**, 100% and 95%.
2. **One line** (text faces at 64 characters: median at least 98%, at least 55% of pages at 98% or more): **holds**, 100% and 91%.
3. **Script and display faces** at 1,024 characters (median at least 98%, at least 65% of pages at 98% or more): **holds**, 99.0% and 79%.
4. **The slant** (at 256 characters, italic mean at least 5 points higher with it; upright means within 0.3 points): **holds**, 6.3 points and 0.01.
5. **No fall** (fewer than 2% of pages end more than a point below their first reading): **holds**, 1 page of 2,016.

## Decisions

* **Four lines are enough: yes.** One line is enough for most pages in a text face.
* **The slant belongs in the page rule: yes.** It is now the default of `ilm.reader read`, together with the one change this test made to the rule: a sign with no printed form cannot be the reading of an inked cell.

## What this shows

* The reader gets used to an ordinary typeface within a line, as a person does. It needs no labelled example of the face and nothing is fitted to it: the shape weight is one fixed number.
* Length matters where the first reading is poor. A handwriting-like face read at 30% from one line is read at 96% from sixteen; the mean over script and display faces climbs from 73.6% to 97.3%. That is [how many occurrences a form needs](hand_from_print_result.md), seen from the side of the page.
* The slant failed its test as a repair to the eye (E48) and as an addition to the old rule (E49), and holds as part of the page rule: it makes the first reading good enough for the contexts to be trusted.
