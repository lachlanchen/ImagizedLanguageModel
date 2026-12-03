# E80 result: a trained engine on the same pages

Protocol: [trained_engine_same_pages_protocol.md](trained_engine_same_pages_protocol.md), registered before the engine was run on any page. Frozen evidence: `references/evidence/e80_trained_engine_same_pages/` (`readings.json`: every line the engine returned; `result.json`). Script: `scripts/e80_trained_engine_same_pages.py`. Run on 3 December 2026 at the lowest priority while E71 trained on the same machine.

## What was done

The 200 pages of [E56](camera_page_result.md) were made again, pixel for pixel: 50 typefaces the reader had never seen, one passage of 24 lines (1,515 characters), four levels of the program that stands for a camera (clean; then turned, blurred, shaded and grainy at a mild, a medium and a heavy level), the seeds of E56. Each grey page was given to Tesseract 5.3.4 with its English model, as installed, under its default page segmentation and as one block of text. Nothing was tried before the test and nothing was changed after it.

The reader's scores are those of E56's frozen result (its registered score: characters right line by line, zero if the 24 lines are not found). The engine has two scores: the same line rule, and the page as one string, which does not punish a split or joined line. The comparison below gives the engine the page-as-one-string score and the better of its two settings at each level; both choices favour the engine.

## Result

Median share of a page's characters right, 50 pages a level:

| level | reader (no trained weight) | engine, default | engine, one block | reader − engine, per face (95% interval) |
|---|---|---|---|---|
| clean | 99.2% | 99.6% | 99.6% | −0.2 points (−0.5 to −0.0) |
| mild | 99.1% | 99.4% | 99.4% | −0.2 (−0.5 to −0.1) |
| medium | 99.0% | 98.8% | 98.5% | +0.1 (−0.2 to +0.3) |
| heavy | 97.0% | 27.5% | 60.7% | +33.9 (+30.9 to +37.7) |

* **Clean, mild, medium: level.** The medians are within 0.4 of a point at all three levels. The engine is ahead on 35 of 50 clean pages and 32 of 50 mild ones, the reader on 28 of 50 medium ones. Pages at 95% or better: reader 98, 100, 96%; engine (better setting) 98, 100, 94%.
* **The engine's failures on easy pages are of layout.** Under its default segmentation its lowest clean page is 50.6% (Catamaran) and its lowest medium page 25.6% (Assistant); as one block the same clean page reads 99.3%. The reader's lowest clean page is 92.4%.
* **Heavy: the engine does not read the page.** As one block its median is 60.7% and its best page 74.8%; no page reaches 90%. It returns 24 lines on 3 of 50 pages. The reader's median is 97.0%, with 64% of pages at 95% or better. The reader is not safe there either: 18% of its heavy pages are below 90%, and on 4 pages it did not find the lines and scored zero; those 4 are the only heavy pages on which the engine is ahead.
* **Time.** The engine takes a median of 0.8 seconds a page on one thread. The reader is a Python program and takes minutes; nothing here is a claim about speed.

## Predictions

| | prediction | outcome |
|---|---|---|
| 1 | engine's clean median at least 98.5% | **held** (99.6%) |
| 2 | reader within 1.0 point of the engine's better median on clean, mild and medium | **held** (−0.4, −0.2, +0.2) |
| 3 | engine's heavy median at least 93% | **failed** (60.7%) |
| 4 | engine's share of heavy pages at 95% or more above the reader's 64% | **failed** (0%) |
| 5 | engine returns 24 lines on at least 90% of clean pages as one block | **held** (100%) |

Three of five held. The two that failed were predictions that the trained engine would cope with the heavy level better than the reader; it does not read that level as given.

## Decision

By the registered rule the untrained eye is **level with a trained engine** on the clean, mild and medium pages and **ahead** at the heavy level.

## What this does and does not show

It answers the referee's question for these pages: 99% on a rendered page in an unseen face is what a standard trained engine gets too, so the reading tests are neither trivially easy nor beyond current engines; the reader reaches the same level with no trained weight and one printed example of each sign.

It does not show where the engine fails at the heavy level. The reader measures and removes the ground, the grain and the tilt of a page before it looks at a letter; the engine was given the grey page and used its own binarisation and layout analysis. Its collapse may be in that preparation and not in its recognition of letters. That is the question of [E80b](trained_engine_prepared_pages_protocol.md), registered after this result: the same engine given each page as the reader prepares it.

The limits registered in the protocol stand: one engine and one model; pages rendered from fonts and damaged by a program, not scans; text faces only; English only; the engine's training faces are unknown and may include some of the 50; and the passage is WikiText, whose spaced punctuation the reader's own model of the language knows and the engine's does not.
