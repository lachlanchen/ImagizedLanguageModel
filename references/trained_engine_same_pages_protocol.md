# E80: a trained engine on the same pages (registered protocol)

Registered 3 December 2026, before the engine was run on any page of E56 and before the test script was written.

## Observed limit

The independent referee's report on the article (`article_referee_report_20261203.md`, weakness 4) says that the reading tests have no baseline: no standard recogniser was run on the same pages, so a reader of the article cannot tell whether 99% on a rendered page in an unseen typeface is hard. The article concedes it ("no trained recogniser was run on the same pages").

## The one change

The reader is replaced by a standard trained engine. Nothing else changes: the same 50 faces, the same passage, the same four levels of the same program that stands for a camera, the same seeds, and so the same pixels, as in [E56](camera_page_result.md). The pages are made again by `scripts/e56_camera_page.py`'s own functions (`e55.page_image`, `camera`).

* **Engine:** Tesseract 5.3.4 with its English model (`eng`, the package `tesseract-ocr-eng` of Ubuntu 24.04), its LSTM recogniser, as installed, with no word list added or removed and no parameter set other than the page segmentation mode. It is given the grey image as a PNG.
* **Two settings, both reported:** the engine's default page segmentation (`--psm 3`) and one uniform block of text (`--psm 6`), which is what these pages are. No other setting is tried, and none is chosen after seeing a score. At each level the comparison uses the better of the two medians, which favours the engine.
* **No development.** The engine is not run on any page before the test. Its output is normalised only as follows, fixed now: Unicode NFKC; curly quotes to straight ones; en and em dashes and the minus sign to a hyphen; runs of white space to one space; lines that are empty after that are dropped.

## Scores

1. **The rule of E56 (line by line):** share of characters right, one minus the summed edit distance of each line of the page against the engine's line over the length of the page; a page on which the engine does not return 24 lines scores zero. This is the reader's own registered score, so the two are compared on it.
2. **Page as one string:** the 24 lines joined by single spaces, the engine's lines joined the same way, one minus the edit distance over the length. This does not punish an engine for splitting or joining lines, and is reported for the engine as the more lenient score. The reader's readings were not kept line by line in E56's frozen result, so the reader has only score 1; comparing the engine's score 2 with the reader's score 1 favours the engine.

Medians, means, the share of pages at 95% or more, the share below 90% and the lowest page are reported at each level, for all faces and for upright and italic faces apart. Differences between reader and engine are per face (the same pixels), with a 95% interval from 2,000 bootstrap resamples of the 50 faces.

## Predictions, fixed now

The engine was trained on rendered lines in several thousand typefaces with synthetic degradation; the reader has no trained weight and knows one printed example of each sign.

1. **Clean pages are easy for a trained engine:** by score 2 the engine's median on clean pages is at least 98.5%.
2. **On clean, mild and medium pages the reader is level with it:** at each of the three levels the reader's median (score 1) is within 1.0 point of the engine's better median (score 2), above or below.
3. **The engine reads the heavy level too:** by score 2 its median at the heavy level is at least 93%.
4. **The engine fails less often under heavy damage:** its share of heavy pages at 95% or more (score 2, better setting) is above the reader's 64%.
5. **The line rule costs the engine little on clean pages:** on at least 90% of clean pages the engine returns 24 lines under `--psm 6`.

## Decision

* The untrained eye is **level with a trained engine on these pages** if prediction 2 holds.
* It is **behind** at a level where its median is more than 1.0 point below the engine's better median, and **ahead** where it is more than 1.0 point above. Each level is reported as it comes out; the article's sentence that no trained recogniser was run on the same pages is replaced by the outcome, whichever it is.

## Resources

One processor thread for the engine (`OMP_THREAD_LIMIT=1`), run at the lowest priority beside E71; 400 readings of one page each; no more than two hours of wall clock. The script saves its readings face by face, resumes from them, and refuses to run once its result is frozen.

## What this is not

One engine, one language model inside it, and pages rendered from fonts and damaged by a program. It is not a comparison on scans or photographs, on handwriting, on script or display faces (E56 has text faces only), or on Chinese. The engine's training fonts are not known to us; some of the 50 faces may be among them. The reader's text is WikiText, with its spaced punctuation and `@-@` marks, which no engine was trained to expect; the reader's own model of the language was built from text of that kind, and that is an advantage of the reader on these pages which the comparison does not remove.
