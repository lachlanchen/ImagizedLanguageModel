# E48: the page's own slant (registered protocol)

Registered 30 November 2026, before any code for this test was written and before any slant was measured on any page.

## Observed failure

In [E47](english_reading_result.md) the eye read thirteen upright Latin faces at a median of 97.5% of their characters and the four italic faces at 88.0%, 98.8%, 84.7% and 61.2%. The eye's frame removes where a sign sits, how large it is and how each axis is stretched. It does nothing about slant. A person reads italics without having been taught them.

## The one change

Slant is a property of the face or the hand, so it is one number for a page, and the page gives it away.

* **Slant of a set of cells.** For each cell take the ink-weighted sums, about the cell's own centre of ink, of `(x - mx)(y - my)` and of `(y - my)^2`. The slant is the sum of the first over the cells divided by the sum of the second: the slope of the line that best gives a point's `x` from its `y`, pooled over all the ink. Shearing every cell by `t` (each point moved sideways by `t` times its height above the centre) changes this number by exactly `t`.
* **Reference.** The same number for the reader's own canonical cells, each character weighted by how often it occurs in the training text. One constant for the model.
* **The page's slant** is its number minus the reference. Every cell of the page is sheared back by it (bilinear resampling, about the cell's centre of ink, then centred sideways on its ink as before) and only then described by the eye of E40. No label is used, nothing is searched, and nothing else changes.

## What is run

The pipeline of E47 and E45 exactly, twice per face: as before, and with the page's slant removed (the development page's slant is measured on the development page).

* **Latin:** the 17 faces and the English reader of E47; pages as in E47.
* **Chinese:** the 11 fresh faces of E43 and E45; pages as in E45.

The font files state their italic angle; it is read only to check the measurement.

## Predictions, fixed now

1. **The measurement is right.** For every Latin face the measured slant is within 0.05 of the tangent of the italic angle the font file states (0 for upright faces).
2. **Italics.** All four italic faces are read better with the slant removed, and their median after getting used to the page is at least 95% (86.4% in E47).
3. **A predicted failure.** Latin Modern Roman Italic stays below 95%: its letters are drawn differently, not only slanted.
4. **No harm.** The median of the 13 upright Latin faces and the median of the 11 fresh Chinese faces, after getting used to the page, each move by less than 0.3 points.

## Decision

* **The eye takes the page's slant out** (it becomes part of the eye and of `ilm.reader read`) if predictions 2 and 4 hold.

## Resources

CPU only, 2 threads; the Chinese half runs after the tests already queued, because the Chinese count memory does not fit beside them. No training by gradient.
