# E56: a page as a camera gives it (registered protocol)

Registered 1 December 2026, before any of the faces or the passage named below was rendered or read, and before the test script was written.

## Observed limit

In [E55](whole_page_result.md) the page was drawn by the computer: level, sharp, white where there is no print. Its closing section says what was not tested: "A photograph is skewed, unevenly lit and noisy." Given such a page, the reader of E55 finds no lines at all: one row of ink runs into the next when the page is turned by a degree, and grain puts ink in every row.

## What is added

`ilm.lines.photograph_to_lines`, and two options of the line reader. Nothing is trained, and nothing is told to the reader about the page.

* **Light.** The ground is the page itself with the print spread away; ink is how much darker than its ground a pixel is, as a share of the ground. Light multiplies, so the share does not depend on it (`Camera.lighting_cancels`).
* **Grain.** The grain is measured from the page (the median difference of neighbouring pixels); the page is smoothed until its grain is 4% of the darkness of the print (`Camera.grain_falls`, `Camera.smoothing_keeps_flat_print`).
* **Tilt.** One number for the page: the turn under which its rows of print are sharpest (`Camera.tilt_blunts_rows`).
* **Blur.** Ink runs from nothing at a floor to full over a ramp of 0.3, so strokes come out solid, as in the reader's own print (`Camera.half_height_stays`). The floor is the one choice left; four are tried (0.2, 0.3, 0.4, 0.5) and the one under which the first six lines read most sensibly (mean log-probability per sign under the count memory) is kept.
* **Lines.** A row belongs to a line if it holds more than 4% of the ink of a well-inked row; a line's strip reaches halfway to its neighbours, so that the tails of p, g and y are kept.
* **Dirt.** A run of ink with less than 4% of an average character's ink may be left unread at the cost of its ink (`Line.speck_costs_at_most_its_ink`); word gaps are found from gaps between runs that are not specks, the widest 3% capped (`Camera.cap_forgets_how_wide`).
* The lines are then read by the reader of E54, with the page deciding as before.

## Development (disclosed; not evidence)

Eight faces already read in E54 and E55 (Public Sans, Unna, Merriweather, Roboto Mono, Jost, Rokkitt Italic, Epilogue, Be Vietnam Pro Italic), one of E54's passages, pages of 24 lines at 36 pixels, photographed at the four levels below. With the settings fixed above, the eight faces read at 98.6% to 99.9% clean, 98.8% to 99.7% mild, 98.3% to 99.7% medium and 66.8% to 99.0% heavy (medians 99.7%, 99.3%, 98.8%, 98.1%). The lowest heavy page is Unna, whose hairlines do not survive the blur. Settings tried and dropped in development: a floor from the page's histogram alone, a bound on the word gap by the letter height, stronger smoothing (grain to 2.5%), a likeness measure in place of sense for choosing the floor.

During development a change to the line finder altered the default reader by one or two characters per page; it was found by re-running a registered number of E55, and the default was restored so that E55 reproduces exactly.

## Material, none of it used before

* **Faces** from the Google Fonts repository, fetched before this protocol by a fixed list of 56 files and not opened (hashes in `data/fonts/latin6/fetched.json`, copied into the result): 50 arrived. Upright and italic of Albert Sans, Aleo, Besley, Faustina, Gelasio, Hanken Grotesk, Inter, Inter Tight, Libre Baskerville, Merriweather Sans, Noticia Text, Overpass, Petrona, Roboto Condensed, Schibsted Grotesk, STIX Two Text; upright only of Alata, Andika, Assistant, Catamaran, DM Mono, DM Serif Text, JetBrains Mono, Maven Pro, Onest, Philosopher, Podkova, Proza Libre, Questrial, Roboto Slab, Rosario, Sen, Sintony, Vesper Libre (34 upright, 16 italic). Tinos, Arimo and Cousine (upright and italic) were on the list and could not be fetched.
* **Passage:** windows 19,000 onward of the English test text, 24 lines of 64 characters.
* **Pages:** one page per face at 36 pixels, drawn as in E55, then photographed by a fixed program at four levels. Paper is grey level 225 and print 30. The page is turned by `tilt` degrees, blurred by a Gaussian of width `blur` pixels, darkened from one corner to the opposite one by up to the share `shade`, and given independent normal grain of standard deviation `grain` grey levels (seed: the face's place in the list).

| Level | tilt | blur | grain | shade |
|---|---|---|---|---|
| clean | 0 | 0 | 0 | 0 |
| mild | 1.0° | 0.6 | 6 | 0.15 |
| medium | −2.0° | 1.0 | 12 | 0.30 |
| heavy | 3.5° | 1.5 | 20 | 0.45 |

* **Score:** share of characters right (one minus the edit distance over the length), per page. If the reader does not find 24 lines the page scores zero.
* **Control:** the reader of E55 on the same images, with ink taken as the share by which a pixel is darker than paper (225).

## Predictions, fixed now

1. **Clean, mild and medium:** at each of the three levels the median over the 50 faces is at least 98%, and at least 90% of the pages are at 95% or more.
2. **Heavy:** the median is at least 93%.
3. **A predicted shortfall:** at the heavy level at least a tenth of the faces fall below 90%.
4. **Tilt:** on every mild, medium and heavy page the measured tilt is within 0.25° of the true one.
5. **The floor follows the damage:** the mean floor kept at the heavy level is higher than at the clean level.
6. **Without the addition nothing is read:** the control finds 24 lines on fewer than a tenth of the mild, medium and heavy pages.
7. **Clean pages are not harmed:** at the clean level the median is no more than half a point below the control's.

## Decision

* **The reader reads a page as this camera gives it** if prediction 1 holds. The heavy level is reported as the limit, whatever it shows.

## What this is not

The camera is a program. It turns, blurs, shades and adds grain; it does not bend the page, look at it from the side, compress the picture or cast a shadow with an edge. No photograph taken by a real camera is read here. One size of print is used; E55 covers size on clean pages.

## Resources

CPU only, two processes of 2 threads, under 2 GB each. No training by gradient.
