# E55 result: a page image at any size

Protocol: [whole_page_protocol.md](whole_page_protocol.md), registered before any of its faces or its passage was read. Evidence: `references/evidence/e55_page_image/result.json`. Script: `scripts/e55_page_image.py`; the addition is `ilm.lines.page_to_lines`. 36 faces from the Google Fonts repository that nothing had opened (file hashes in the evidence), one passage of English test text that nothing had read. A page is one image of 24 lines drawn by the face at 18, 28, 36 or 48 pixels; the reader is given the image and nothing else, and finds the lines, their frame and the size of the letters itself.

**The decision holds: the median face is read at 98.7%, 99.5%, 99.7% and 99.7% of its characters at 18, 28, 36 and 48 pixels (bars: 96% and 98.5%). Prediction 1 holds, prediction 2 (the three larger sizes within a point) holds, prediction 3 (small print worse) holds.**

Pixels per line of print:

| | 18 | 28 | 36 | 48 |
|---|---|---|---|---|
| All 36 faces, median | 98.7% | 99.5% | 99.7% | 99.7% |
| All, mean | 97.4% | 99.1% | 99.4% | 99.6% |
| All, pages at 95% or more | 86% | 97% | 100% | 100% |
| All, lowest face | 84.9% | 88.8% | 96.7% | 98.2% |
| 23 upright faces, median | 99.1% | 99.6% | 99.7% | 99.7% |
| 13 italic faces, median | 97.7% | 99.5% | 99.6% | 99.7% |

Score: one minus the edit distance between what was read and the text, over the length of the text; spaces count. Every page had its 24 lines found.

## Predictions

1. **Any of these sizes (median at least 98.5% at 28, 36 and 48 pixels; at least 96% at 18): holds.**
2. **Size does not matter above small print (medians at 28, 36, 48 within a point): holds.** Spread 0.16 points.
3. **Small print is worse (mean at 18 below each larger size): holds.** 97.4% against 99.1%, 99.4%, 99.6%.

## Decision

* **The reader reads a page image at any of these sizes: yes.**

## By face

| Face | 18 | 28 | 36 | 48 |
|---|---|---|---|---|
| Jost | 98.2% | 98.6% | 99.9% | 99.9% |
| Rokkitt | 97.5% | 99.8% | 99.9% | 99.9% |
| Urbanist | 86.7% | 99.1% | 99.1% | 99.5% |
| Yrsa | 99.1% | 99.3% | 99.9% | 99.7% |
| Plus Jakarta Sans | 97.5% | 98.4% | 98.6% | 99.7% |
| Red Hat Text | 96.6% | 99.7% | 99.8% | 99.9% |
| Epilogue | 99.8% | 99.7% | 99.7% | 99.7% |
| Jost Italic | 97.2% | 99.3% | 99.8% | 99.8% |
| Rokkitt Italic | 96.4% | 99.7% | 99.9% | 99.5% |
| Urbanist Italic | 86.9% | 98.9% | 96.7% | 98.8% |
| Yrsa Italic | 97.7% | 99.0% | 99.5% | 99.5% |
| Plus Jakarta Sans Italic | 94.7% | 99.1% | 99.2% | 99.5% |
| Red Hat Text Italic | 99.3% | 99.5% | 99.6% | 99.7% |
| Epilogue Italic | 99.4% | 100.0% | 99.9% | 99.7% |
| Atkinson Hyperlegible | 98.1% | 98.3% | 99.2% | 99.3% |
| Atkinson Hyperlegible Italic | 98.2% | 99.9% | 100.0% | 100.0% |
| Be Vietnam Pro | 99.7% | 99.8% | 99.9% | 99.8% |
| Be Vietnam Pro Italic | 99.2% | 99.7% | 99.7% | 99.7% |
| IBM Plex Sans Condensed | 99.9% | 99.3% | 99.7% | 98.9% |
| IBM Plex Sans Condensed Italic | 96.9% | 99.7% | 98.9% | 99.8% |
| B612 | 99.7% | 99.7% | 99.7% | 99.7% |
| B612 Italic | 98.9% | 99.7% | 99.7% | 99.7% |
| B612 Mono | 99.3% | 99.6% | 99.6% | 99.6% |
| B612 Mono Italic | 99.3% | 99.3% | 99.3% | 99.3% |
| Unna | 99.7% | 99.5% | 99.8% | 99.8% |
| Unna Italic | 94.8% | 99.5% | 97.7% | 99.0% |
| Lusitana | 99.3% | 99.4% | 99.7% | 99.5% |
| Martel | 99.5% | 99.7% | 99.9% | 99.6% |
| Oswald | 84.9% | 88.8% | 98.3% | 98.2% |
| Pridi | 97.7% | 99.4% | 99.5% | 99.5% |
| Varela | 99.9% | 99.9% | 99.7% | 99.9% |
| Hind | 99.9% | 99.6% | 99.5% | 99.6% |
| Prata | 98.8% | 99.7% | 99.3% | 99.1% |
| Alice | 98.7% | 99.6% | 99.9% | 99.9% |
| Average | 99.9% | 99.8% | 99.7% | 99.7% |
| Signika | 97.6% | 98.7% | 99.2% | 99.6% |

## A filing error, corrected

The protocol was first committed as `page_image_protocol.md`, a name already held by the protocol of E34 (the page as one image), and replaced that file for a few commits. E34's protocol has been restored from the history, unchanged, and this protocol is now `whole_page_protocol.md` with the text it was registered with. No result of either test is affected.

## What this shows

* A page of print can be handed to the reader as it is: one image, at the size it happens to have. `python3 -m ilm.reader read --model models/reader_en --image page.png --lines` does this.
* The size of the letters is found from the page (the band of rows that holds most of a line's ink, or the rows of the steepest rise and fall), and where the two disagree the eye chooses the one under which the page looks more like print it knows.
* Small print loses a little: at 18 pixels a letter's small parts are two or three pixels and the page has to be enlarged before it is read.
* Limits: clean, level pages drawn by the computer, in Latin script. A photograph is skewed, unevenly lit and noisy, and none of that is tested.
