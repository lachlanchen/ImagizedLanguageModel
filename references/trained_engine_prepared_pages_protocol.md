# E80b: the trained engine given the reader's own preparation of the page (registered protocol)

Registered 3 December 2026, after [E80](trained_engine_same_pages_protocol.md) was frozen and before the engine was run on any prepared page.

## Observed failure

In E80 the trained engine (Tesseract 5.3.4, English model, as installed) is level with the untrained reader on the clean, mild and medium pages of E56 (medians 99.6, 99.4, 98.8% against 99.2, 99.1, 99.0%), and at the heavy level it reads a median of 60.7% of the page (one block of text; 27.5% under its default segmentation), no page at 95% or more, where the reader reads 97.0%. Two of E80's predictions said the engine would read the heavy level; both failed.

E80 cannot say where the engine fails. The heavy level turns the page by 3.5 degrees, blurs it, shades it from one corner to the other by 45% and adds grain. The reader measures the ground, the grain and the tilt of each page and removes them before it looks at a letter (`ilm.lines.clean_page`, `page_tilt`, `level`). The engine has its own preparation (its binarisation and layout analysis). So the engine's collapse may be in its preparation of the page, in its recognition of blurred print, or in both; and the reader's lead may be nothing more than a better preparation, which anyone could put in front of the engine.

## The one change

The engine is given the page as the reader prepares it. For every face and level of E56 (the same pixels again):

* `tilt = page_tilt(clean_page(gray, quiet=0.04))`, as in `photograph_to_lines`;
* `ink = level(clean_page(gray, floor=F, quiet=0.04, ramp=0.3), tilt)`, where F is the floor the reader kept for that page in E56's frozen result (`floor`); on the four heavy pages where the reader found no 24 lines and kept a floor all the same, that floor; if a page has no floor recorded, the page's own Otsu floor (`floor=None`);
* the engine reads `255 − ink` (dark print on a white ground) as a PNG.

The floor was chosen by the reader with its own sense of the text; handing it over gives the engine the benefit of that choice. Nothing else changes from E80: the two page segmentation settings, the normalisation of the output, the two scores, the better of the two medians taken for the engine.

## Predictions, fixed now

1. **The preparation was the larger part of the engine's failure:** on the prepared heavy pages the engine's median (page as one string, better setting) is at least 90%.
2. **Where the page was easy the preparation changes little:** on clean, mild and medium pages the engine's median on the prepared page is within 1.0 point of its median on the raw page in E80.
3. **Given the same preparation the trained engine is not behind the untrained reader:** on the prepared heavy pages the engine's median is no more than 1.0 point below the reader's 97.0%.
4. **And it fails less often:** its share of prepared heavy pages at 95% or more is above the reader's 64%.

## Decision

At the heavy level:

* the reader's lead over the engine **is in preparing the page** if prediction 3 holds (the engine, given the reader's preparation, comes within 1.0 point of the reader or passes it);
* it is **in the reading as well** if the engine on the prepared page stays more than 1.0 point below the reader.

The article states whichever comes out, beside E80's numbers, and names the page preparation as the reader's contribution in the first case.

## Resources

As E80: one thread, lowest priority beside E71 and E81, 400 readings, at most one hour. Readings saved face by face; the script resumes and refuses to run once its result is frozen.

## What this is not

The prepared page is the reader's intermediate image, made for the reader's eye (solid strokes at the reader's own letter size is done later, line by line; here the page keeps its size). An engine trained on grey scans may read a hard-thresholded page worse than a softly cleaned one; no other preparation is tried, because choosing among preparations by the engine's score would be development on the test pages. One engine, one model, rendered pages; the limits of E80 stand.
