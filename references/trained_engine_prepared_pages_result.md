# E80b: the trained engine given the reader's own preparation of the page (result)

Protocol: [trained_engine_prepared_pages_protocol.md](trained_engine_prepared_pages_protocol.md), registered 3 December 2026 after [E80](trained_engine_same_pages_result.md) was frozen and before the engine was run on any prepared page. Script: `scripts/e80b_trained_engine_prepared_pages.py`. Frozen result: `references/evidence/e80b_trained_engine_prepared_pages/result.json` (every reading in `readings.json`).

## What was done

The 200 pages of E56 again (50 faces the reader had not seen, four levels of damage, the same pixels). Each page was prepared as the reader prepares it before it looks at a letter: the ground and the grain removed (`ilm.lines.clean_page`, with the floor the reader kept for that page in E56), the tilt measured and undone (`page_tilt`, `level`). Tesseract 5.3.4 with its English model read the prepared page under the same two page settings as in E80, scored in the same two ways; the better of the two medians is taken for the engine. No trained weight is in the preparation.

## Result

Median share of a page's 1,515 characters read correctly, the page as one string.

| level | the reader (E56) | the engine on the raw page (E80) | the engine on the prepared page | pages at 95% or more: reader, engine prepared | lowest page: reader, engine prepared |
|---|---|---|---|---|---|
| clean | 99.2% | 99.6% | 99.5% | 98%, 94% | 92.4%, 26.9% |
| mild | 99.1% | 99.4% | 99.5% | 100%, 98% | 95.0%, 89.2% |
| medium | 99.0% | 98.8% | 99.5% | 96%, 100% | 94.1%, 98.4% |
| heavy | 97.0% | 60.7% | **99.3%** | 64%, **100%** | 0%, 96.6% |

On the heavy pages the reader's preparation lifts the trained engine from a median of 60.7% to 99.3% (per face +38.9 points, 95% interval 34.5 to 44.1), every page at 95% or more and the worst at 96.6%. Given the same preparation the engine is ahead of the untrained reader: the reader minus the engine is −2.5 points per face (−3.8 to −1.6), and the reader reads 64% of the heavy pages to 95% where the engine now reads all of them. On medium pages the preparation gains the engine 0.6 points (0.5 to 0.9); on clean and mild pages it changes the median by 0.1.

Under its default page setting the engine lost lines on three prepared clean pages and one mild page (the lowest clean page 26.9%); as one block of text its lowest clean page is 98.1% and every page at every level is at 95% or more. The medians of the two settings agree to a tenth of a point at every level, and the rule fixed beforehand takes the better median, which the default setting has by rounding.

## Predictions

| | prediction | outcome |
|---|---|---|
| 1 | The preparation was the larger part of the engine's failure: at least 90% on prepared heavy pages | held: 99.3% |
| 2 | Where the page was easy the preparation changes little: within 1.0 point on clean, mild and medium | held: −0.1, +0.1, +0.6 |
| 3 | Given the same preparation the engine is not behind the reader: no more than 1.0 point below 97.0% | held: 2.3 points above (per face 2.5) |
| 4 | And it fails less often: more than 64% of prepared heavy pages at 95% or more | held: 100% |

All four held.

## Decision, by the registered rule

At the heavy level the reader's lead over the trained engine **is in preparing the page**, not in reading it. The article says so beside E80's numbers and names the preparation as the contribution: an untrained cleaning of a page (its ground, its grain, its tilt, each measured on the page itself) that takes a standard trained engine from 61% to 99% on the heavily damaged pages. On a prepared page the trained engine reads more than the untrained reader, by about two characters in a hundred, and fails on no page where the reader fails on a third.

What stays with the reader is what E56 claimed and no more: with no trained weight and one example of each letter it reads these pages at 97.0% to 99.2%, level with a trained engine where the page is easy; and its preparation is what a trained engine lacked where the page was hard.

## Limits

One engine, one model, rendered pages damaged by a program, one preparation (the reader's; no other was tried, as registered). The floor handed to the engine was chosen by the reader with its own sense of the text, which gives the engine the benefit of that choice. Whether the preparation helps on photographs of paper has not been measured.

## Conditions

One thread at the lowest priority, beside E71's two arms, E81, E81c, E82's check and E83. The 400 readings took 5,613 seconds of wall clock where the protocol allowed an hour: the machine was shared, and the preparation of a page (not the engine) is most of the time. No change to the script after the first page was read.
