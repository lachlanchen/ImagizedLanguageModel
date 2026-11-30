# E53 result: reading lines that are not cut into cells

Protocol: [line_reading_protocol.md](line_reading_protocol.md), registered before the test script and before any of its faces or passages was read. Evidence: `references/evidence/e53_line_reading/result.json`. Script: `scripts/e53_line_reading.py`; the reader is `ilm/lines.py`. 40 faces from the Google Fonts repository that nothing had opened (file hashes in the evidence), four passages of English test text that nothing had read, pages of 24 lines drawn by each face with its own letter widths and spacing: 160 pages. The reader is given the line images and nothing else.

**The decision fails by its bar, narrowly in the median and clearly in the spread. Given lines of print with no cell boundaries, in faces it has never seen, the reader gets a median of 97.9% of the characters of an upright page right (95.7% at first reading) where 98% was predicted, and 68% of upright pages at 95% or better where 90% was predicted. Italic pages: 95.1% (80.4% at first reading), above the 93% predicted. The other three predictions hold.**

| | Faces | Pages | First reading, median | End, median | End, mean | Lowest page | Pages at 95% or more | at 98% or more |
|---|---|---|---|---|---|---|---|---|
| Upright | 23 | 92 | 95.7% | **97.9%** | 95.2% | 67.7% | 68% | 48% |
| Italic | 17 | 68 | 80.4% | **95.1%** | 90.5% | 56.7% | 51% | 24% |

Score: one minus the edit distance between what was read and the text, over the length of the text; spaces count.

## Predictions

1. **Upright faces (median at least 98%; at least 90% of pages at 95% or more): fails.** 97.9% and 68%.
2. **Italic faces (median at least 93%): holds.** 95.1%.
3. **The page helps (end better than first on at least 90% of pages): holds.** 94%.
4. **Italic at least a point below upright: holds.** 2.7 points.

## Decision

* **The reader reads lines that are not cut into cells: no, by the registered bar.**

## By face (median over the four passages)

| Upright face | First reading | End | Lowest passage | Measured slant |
|---|---|---|---|---|
| Noto Serif | 96.6% | 96.7% | 93.6% | +0.00 |
| Noto Sans | 96.5% | 99.2% | 97.9% | +0.00 |
| Open Sans | 98.6% | 98.5% | 97.1% | -0.00 |
| Roboto | 96.7% | 99.2% | 97.4% | +0.01 |
| Montserrat | 76.6% | 76.2% | 72.8% | +0.02 |
| Raleway | 88.7% | 92.2% | 87.2% | +0.03 |
| Josefin Sans | 66.1% | 90.7% | 67.7% | -0.01 |
| Crimson Pro | 86.7% | 89.4% | 89.1% | -0.01 |
| Literata | 97.0% | 97.2% | 81.1% | +0.02 |
| Newsreader | 92.1% | 94.7% | 92.7% | -0.01 |
| DM Sans | 98.7% | 99.1% | 98.4% | +0.01 |
| Source Serif 4 | 97.3% | 97.7% | 96.6% | +0.01 |
| Poppins | 87.8% | 99.7% | 98.4% | +0.01 |
| Ubuntu | 97.1% | 99.1% | 98.5% | +0.01 |
| Zilla Slab | 89.6% | 93.8% | 90.4% | +0.00 |
| Arvo | 98.1% | 99.7% | 97.3% | +0.03 |
| DM Serif Display | 65.2% | 84.8% | 84.0% | +0.01 |
| Domine | 96.6% | 99.1% | 97.5% | -0.01 |
| Quattrocento | 94.9% | 96.5% | 93.6% | -0.04 |
| Oxygen | 95.9% | 98.4% | 97.8% | +0.02 |
| Space Grotesk | 93.0% | 99.5% | 97.6% | +0.03 |
| Fira Code | 99.1% | 99.3% | 98.7% | +0.02 |
| Overpass Mono | 96.3% | 98.9% | 98.8% | +0.01 |

| Italic face | First reading | End | Lowest passage | Measured slant |
|---|---|---|---|---|
| Noto Serif Italic | 84.9% | 97.5% | 94.3% | -0.12 |
| Noto Sans Italic | 85.1% | 97.8% | 94.9% | -0.17 |
| Open Sans Italic | 88.0% | 98.2% | 95.8% | -0.16 |
| Roboto Italic | 93.8% | 97.0% | 95.2% | -0.11 |
| Montserrat Italic | 74.7% | 87.9% | 85.8% | -0.12 |
| Raleway Italic | 73.1% | 91.2% | 85.4% | -0.15 |
| Josefin Sans Italic | 66.5% | 91.9% | 76.8% | -0.08 |
| Crimson Pro Italic | 63.9% | 81.6% | 78.8% | -0.14 |
| Literata Italic | 80.4% | 97.5% | 96.8% | -0.05 |
| Newsreader Italic | 49.1% | 66.9% | 58.9% | -0.17 |
| DM Sans Italic | 98.3% | 98.6% | 97.6% | -0.16 |
| Source Serif 4 Italic | 74.8% | 92.9% | 92.4% | -0.11 |
| Poppins Italic | 88.1% | 99.7% | 98.3% | -0.16 |
| Ubuntu Italic | 84.8% | 96.7% | 95.2% | -0.17 |
| Zilla Slab Italic | 72.2% | 93.6% | 86.2% | -0.03 |
| Arvo Italic | 85.8% | 98.4% | 97.4% | -0.13 |
| DM Serif Display Italic | 51.8% | 59.7% | 56.7% | -0.15 |

An example line (Noto Sans, first passage):

```
text   mos was picked to start against Valencia at Old Trafford . Pablo
first  mos was picked to start aɡainst Valenda at Old Trafford . Pablo
end    mos was picked to start against Valencia at Old Trafford . Pablo
```

## Why it fell short (analysis after the test)

* The six lowest upright faces are Montserrat (76.2%), DM Serif Display (84.8%), Crimson Pro (89.4%), Josefin Sans (90.7%), Raleway (92.2%), Zilla Slab (93.8%). They are wide, geometric, tightly set or heavy display faces. The reader cuts a run of ink where it is wider than 13 columns and thins out, takes pieces of at most 40 columns, and weighs shape by a piece's ink against the ink of its own print. Those numbers are in pixels of the reader's own print. A face whose letters are wider or larger at the same nominal size is cut in the wrong places.
* The eye's description does not depend on size. The cutting did. A person reading a larger or wider face sees it in its own proportions.

## What follows

Development after this test, on these same faces (now seen): bringing the page to the reader's own letter height did not help, because the height measured from runs of joined letters misleads. Two things did: offering the reader more places to cut and leaving the choice to shape and sense (which can only raise the best total, `Line.table_mono`), and finding word gaps with a mixture of two distributions, which allows many letter gaps and few word gaps. They are tested on faces never seen in [E54](line_cuts_protocol.md).
