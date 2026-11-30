# E53: reading lines that are not cut into cells (registered protocol)

Registered 30 November 2026, before the test script was written and before any of the faces or passages named below was rendered or read.

## Observed limit

Every test of the eye so far gave it one sign per cell. Print does not come that way: letters have their own widths, sit on a line, and touch. The theorem for cutting a line (`Line.table_is_best`) has had no test.

## Development (disclosed; not evidence)

`ilm/lines.py` was developed on the faces of E47 and E49 and two passages used before. On 28 text faces and two passages of 24 lines: upright faces, 96.7% of characters right at first reading (median) and 98.9% at the end (lowest page 97.8%); italic faces 83.2% and 96.4% (lowest 76%). A third pass added nothing.

## What is run

A page is 24 lines. Each line is drawn by the face itself, with its own letter widths and spacing, as one image 32 pixels high. The reader is given the line images and nothing else.

1. **Slant.** The page's slant is measured from the ink of its runs of inked columns no wider than 22 columns, less the same measure on lines in the reader's own print; if it is 0.05 or more the lines are sheared upright about the baseline.
2. **Pieces.** Runs of inked columns are atoms; a run wider than 13 columns is also cut where its column profile has a lowest point below 0.45 of its mean. A piece is one to four neighbouring atoms, at most 40 columns, not spanning a word gap. A word gap is a gap wider than the cut between the two groups of gap widths on the page.
3. **First reading.** Each piece is put in a 32×32 cell in the line's frame (baseline at a fixed row, centred sideways) and described by the eye of E40; prototypes are the reader's printed characters in the same frame. The cut and the signs are chosen together by a beam over atoms (width 24, eight signs per piece): shape weight 4/0.07 times similarity times the piece's ink relative to an average printed character, plus the log-probability of each sign under the count memory of order four.
4. **The page decides.** Pieces that match at 0.97 or more by the eye are one form. The rule of E49 runs on the forms, with a sign allowed to more than one form.
5. **A second pass.** For every sign the mean description of its pieces on this page is added as an example of that sign; steps 3 and 4 are repeated once.

Reader: the committed English model (`models/reader_en`), its count memory only. Nothing is trained and no page of any face is labelled.

## Material, none of it used before

* **Faces** from the Google Fonts repository (fetched before this protocol by a fixed list; not opened): upright and italic of Noto Serif, Noto Sans, Open Sans, Roboto, Montserrat, Raleway, Poppins, Ubuntu, Josefin Sans, Zilla Slab, Crimson Pro, Literata, Newsreader, Arvo, DM Sans, Source Serif 4, DM Serif Display; upright only of Domine, Quattrocento, Oxygen, Space Grotesk, Fira Code, Overpass Mono (23 upright, 17 italic).
* **Passages:** four, starting at windows 5,000, 9,000, 13,000 and 17,000 of the English test text; from each, 24 × 64 characters, cut into lines every 64 characters, runs of white space made one space.
* **Score of a page:** one minus the edit distance between what was read and the text, over the length of the text, summed over its lines. Spaces count.

## Predictions, fixed now

1. **Upright faces:** the median page is read at 98% or more, and at least 90% of the pages at 95% or more.
2. **Italic faces:** the median page is read at 93% or more.
3. **The page helps:** the end reading is better than the first on at least 90% of all pages.
4. **A predicted shortfall:** the italic median is at least one point below the upright median.

## Decision

* **The reader reads lines that are not cut into cells** if prediction 1 holds.

## Resources

CPU only, 2 threads, under 2 GB. No training by gradient.
