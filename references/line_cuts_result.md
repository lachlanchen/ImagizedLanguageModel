# E54 result: more places to cut

Protocol: [line_cuts_protocol.md](line_cuts_protocol.md), registered before the test script and before any of its faces or passages was read. Evidence: `references/evidence/e54_line_cuts/result.json`. Script: `scripts/e54_line_cuts.py`; the reader is `ilm/lines.py`. 46 faces from the Google Fonts repository that nothing had opened (file hashes in the evidence), two passages of English test text that nothing had read, pages of 24 lines drawn by each face with its own letter widths and spacing. The reader is given the line images and nothing else.

**The decision holds: the reader reads lines that are not cut into cells. On faces it has never seen it gets a median of 99.4% of the characters of an upright page right (97.2% at first reading), with 96% of upright pages at 95% or better, and 99.3% of an italic page (89.1% at first reading). Predictions 1 and 2 hold. Prediction 3 fails in one half: on the same pages the changed reader is 1.0 points above E53's on upright faces, where 2 were predicted (3.6 on italic).**

| | Faces | Pages | First reading, median | End, median | End, mean | Lowest page | Pages at 95% or more | at 98% or more |
|---|---|---|---|---|---|---|---|---|
| Upright | 27 | 54 | 97.2% | **99.4%** | 98.2% | 73.0% | 96% | 80% |
| Italic | 19 | 38 | 89.1% | **99.3%** | 98.1% | 78.6% | 84% | 79% |

Score: one minus the edit distance between what was read and the text, over the length of the text; spaces count.

## Against the reader of E53, on the same pages (first passage)

| | E53's reader, mean | Changed reader, mean | Medians | Pages better / worse |
|---|---|---|---|---|
| Upright | 96.5% | 97.6% | 98.6% / 98.8% | 17 / 7 |
| Italic | 94.7% | 98.3% | 96.7% / 99.1% | 17 / 1 |

## Predictions

1. **Upright faces (median at least 98%; at least 80% of pages at 95% or more): holds.** 99.4% and 96%.
2. **Italic faces (median at least 95%): holds.** 99.3%.
3. **Against E53's reader (upright mean at least 2 points higher; italic not lower): fails.** Upright +1.0 points; italic +3.6. These faces were easier for E53's reader than E53's own had been (a mean of 96.5% here), so there was less to gain on upright pages than development suggested.

## Decision

* **The reader reads lines that are not cut into cells: yes.**

## By family: changed reader on the two passages (E53's reader on the first)

| Family | Upright | Italic |
|---|---|---|
| Merriweather | 99.7% / 99.7% (99.6%) | 99.2% / 99.9% (98.8%) |
| Cormorant | 73.0% / 81.5% (72.0%) | 93.6% / 78.6% (87.8%) |
| Mulish | 97.7% / 98.8% (97.2%) | 98.6% / 99.3% (96.7%) |
| Exo 2 | 97.3% / 98.0% (98.6%) | 97.1% / 99.3% (98.1%) |
| Cabin | 98.7% / 99.6% (99.0%) | 98.9% / 99.2% (79.0%) |
| Asap | 99.1% / 99.4% (98.9%) | 99.0% / 99.9% (97.4%) |
| Archivo | 99.2% / 99.9% (97.6%) | 99.5% / 99.9% (93.9%) |
| IBM Plex Sans | 98.7% / 99.5% (98.8%) | 99.8% / 99.6% (99.0%) |
| Public Sans | 98.8% / 99.9% (98.9%) | 99.0% / 99.9% (98.8%) |
| Chivo | 99.5% / 99.9% (99.4%) | 99.4% / 99.8% (98.2%) |
| Figtree | 97.9% / 99.9% (97.7%) | 99.1% / 99.0% (99.0%) |
| Roboto Mono | 99.7% / 99.9% (99.7%) | 99.7% / 99.9% (99.6%) |
| Gentium Plus | 99.2% / 99.4% (99.0%) | 98.1% / 94.4% (87.8%) |
| Charis SIL | 98.4% / 99.7% (97.8%) | 94.3% / 96.5% (90.1%) |
| Barlow | 98.2% / 99.8% (98.0%) | 99.1% / 99.7% (96.7%) |
| Kanit | 98.9% / 99.1% (98.9%) | 99.7% / 99.7% (92.0%) |
| Sarabun | 99.4% / 100.0% (95.9%) | 99.5% / 99.9% (93.6%) |
| Alegreya Sans | 95.1% / 97.6% (83.8%) | 94.3% / 94.5% (93.0%) |
| Ubuntu Mono | 99.7% / 99.7% (99.7%) | 99.8% / 99.6% (99.8%) |
| Manrope | 98.0% / 98.8% (95.6%) |  |
| Heebo | 98.2% / 99.7% (97.5%) |  |
| Quicksand | 98.9% / 100.0% (98.7%) |  |
| Lexend | 99.7% / 99.9% (97.9%) |  |
| Outfit | 95.6% / 97.6% (88.8%) |  |
| Sora | 96.4% / 99.5% (98.2%) |  |
| Inconsolata | 99.6% / 99.6% (99.6%) |  |
| Share Tech Mono | 99.5% / 99.6% (99.6%) |  |

An example line (Merriweather Italic, first passage):

```
text  more than 160 @,@ 000 for four consecutive sold @-@ out concert
read  more than 160 @,@ 000 forfour consecutive sold @-@ out concert
```

## What this shows

* Reading print does not need the page cut up beforehand. Finding the letters and reading them are one search: many ways of cutting a line are tried at once and the one that is best as shapes and as text is kept, and the page then settles what each of its letter forms is.
* Offering more places to cut helped because the choice among them is safe: the shape term is weighted by ink, so a needless cut earns nothing.
* What it does not read: a light, high-contrast display face (Cormorant, 77.3%), whose hairlines fall below the ink threshold and break letters apart.
* The lines here are drawn clean by the face itself, with the baseline known. A photographed page has to be found, straightened and split into lines first; that is not tested.
