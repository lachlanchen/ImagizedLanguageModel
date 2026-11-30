# E55: a page image at any size (registered protocol)

(First committed under the name `page_image_protocol.md`, which belongs to E34; moved here with its text unchanged.)

Registered 30 November 2026, before any of the faces or the passage named below was rendered or read. (The test script was drafted alongside this protocol and is committed after it; it had not been run.)

## Observed limit

In [E54](line_cuts_result.md) the reader was handed each line as its own image, drawn at one size with the baseline at a known row. A page is one image, at whatever size it was printed or photographed. In development, bringing a page to the reader's size by the height of its runs of ink failed (E53's outlook): joined letters mislead that measure.

## The one addition

`ilm.lines.page_to_lines`: from one page image, the lines in the reader's frame.

* **Lines** are runs of inked rows.
* **The frame of a line** (top of the small letters, baseline) is found from its ink per row in two ways: as the longest run of rows with at least half the ink of a well-inked row, and as the rows of the steepest rise and fall. The page's letter height is the median over its lines.
* **The eye chooses.** The page is cut both ways, each resized so that its letter height is that of the reader's own print; the way under which the page's runs of ink look more like print the reader knows (mean best similarity) is kept.
* The lines are then read by the reader of E54, unchanged.

## Development (disclosed; not evidence)

On 18 faces of E53 and E54 and one of E54's passages, pages of 24 lines drawn at 18, 28, 36 and 48 pixels: medians of about 98.2%, 99.3%, 99.3% and 99.4% of characters right; the two lowest pages, 86% and 91%, were fine serif faces at 18 pixels.

## Material, none of it used before

* **Faces** from the Google Fonts repository (fetched before this protocol by a fixed list; not opened): upright and italic of Atkinson Hyperlegible, Be Vietnam Pro, IBM Plex Sans Condensed, Jost, Rokkitt, Urbanist, Yrsa, Plus Jakarta Sans, Red Hat Text, B612, B612 Mono, Epilogue, Unna; upright only of Lusitana, Martel, Oswald, Pridi, Varela, Hind, Prata, Alice, Average, Signika (23 upright, 13 italic). Libre Caslon Text was on the list and could not be fetched.
* **Passage:** windows 15,000 onward of the English test text, 24 lines of 64 characters.
* **Pages:** one image per face and size (18, 28, 36, 48 pixels), the lines one under another at 1.5 times the size, drawn by the face with its own spacing. The reader is given the image and nothing else. If it does not find 24 lines the page scores zero.

## Predictions, fixed now

1. **Any of these sizes:** the median over the 36 faces is at least 98.5% at 28, 36 and 48 pixels, and at least 96% at 18.
2. **Size does not matter above small print:** the medians at 28, 36 and 48 pixels are within one point of each other.
3. **A predicted shortfall:** the mean at 18 pixels is below the mean at each larger size.

## Decision

* **The reader reads a page image at any of these sizes** if prediction 1 holds.

## What this is not

The pages are drawn clean and level by the computer. A photograph is skewed, unevenly lit and noisy; none of that is tested here.

## Resources

CPU only, two processes of 2 threads, under 2 GB each. No training by gradient.
