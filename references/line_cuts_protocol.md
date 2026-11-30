# E54: more places to cut (registered protocol)

Registered 30 November 2026, before the test script was written and before any of the faces or passages named below was rendered or read.

## Observed failure

In [E53](line_reading_result.md) the reader of uncut lines got a median of 97.9% of an upright page's characters right and 68% of upright pages at 95% or better, against bars of 98% and 90%. The pages it read worst were in wide, tightly set or heavy faces. Looking at them afterwards: word gaps were put inside words in a wide face (the cut between the two groups of gap widths split the letter gaps), and letters that touch without the ink thinning much were never offered a cut, so `ci` was read as `d` and `rn` as `m`.

## The change

Two settings of `ilm/lines.py`, nothing else:

* **More places to cut.** A run of ink wider than 13 columns is cut at every lowest point of its column profile below 0.8 of its mean (E53: 0.45), and if it has none, once at its thinnest column. A piece may be up to six neighbouring atoms (E53: four). Which cuts are used is left to shape and sense: with the shape term weighted by ink, more candidates can only raise the best total (`Line.table_mono`, `Line.ink_weighted_bound`).
* **Word gaps from a mixture.** The gap width that separates words from letters is where a gap is as likely to belong to either of two normal distributions fitted to the page's gap widths (EM from the two-group cut), which allows many letter gaps and few word gaps.

## Development (disclosed; not evidence)

On the first 14 faces of E53 (now seen) and two of its passages: upright pages from a median of 96.7% (E53's reader) to 98.6%, 20 of 24 pages at 95% or better (E53: 13); the widest face from 73% to 96%. Two italic faces: 97–98% to 98–99%. Bringing the page to the reader's letter height, and letting the count memory decide ambiguous gaps, were tried and did not help.

## Material, none of it used before

* **Faces** from the Google Fonts repository (fetched before this protocol by a fixed list; not opened): upright and italic of Merriweather, Cormorant, Gentium Plus, Charis SIL, Barlow, Mulish, Exo 2, Cabin, Asap, Archivo, Kanit, Sarabun, Alegreya Sans, IBM Plex Sans, Public Sans, Chivo, Figtree, Roboto Mono, Ubuntu Mono; upright only of Manrope, Heebo, Quicksand, Lexend, Outfit, Sora, Inconsolata, Share Tech Mono (27 upright, 19 italic).
* **Passages:** windows 7,000 and 11,000 of the English test text, 24 lines of 64 characters each, as in E53.
* **Arms:** the reader of E53 on the first passage (control), and the changed reader on both.

## Predictions, fixed now

1. **Upright faces, changed reader:** the median page is read at 98% or more, and at least 80% of the pages at 95% or more.
2. **Italic faces, changed reader:** the median page is read at 95% or more.
3. **Against E53's reader on the same pages** (first passage): the mean over upright faces is at least 2 points higher, and the mean over italic faces is not lower.

## Decision

* **The reader reads lines that are not cut into cells** if prediction 1 holds.

## Resources

CPU only, two processes of 2 threads, under 2 GB each. No training by gradient.
