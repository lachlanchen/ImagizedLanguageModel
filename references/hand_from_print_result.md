# E51 result: a hand never seen, read from print

Protocol: [hand_from_print_protocol.md](hand_from_print_protocol.md), registered before the test script and before the page was read. Evidence: `references/evidence/e51_hand_from_print/result.json`. Script: `scripts/e51_hand_from_print.py`. Pages: 32,768 characters of Chinese test text that nothing had read, each in one sample number of the handwriting set (44 to 53); characters the set lacks stand in print and are taken as read.

**The decision holds: the reader reads a hand it has never seen from print alone. Knowing only the printed form of each character, with no handwritten example of any kind, it reads 37.2% of the handwritten tokens of the median page at first reading, 40.1% by the rule of E45, and 91.4% when the page decides; the lowest of the ten pages is 83.7%. Two of the four predictions fail: from stored examples the page deciding reaches 95.7%, not the 97% predicted, and is not better than E45's rule on every page; and E45's rule from print passes 50% on three pages.**

| Sample | Characters in the sample | Handwritten share of the page | Stored examples: first | E45 | page decides | Print alone: forms the eye names | first | E45 | page decides |
|---|---|---|---|---|---|---|---|---|---|
| 44 | 4,787 | 61% | 87.0% | 92.7% | 95.7% | 15% | 36.3% | 39.2% | **91.2%** |
| 45 | 4,787 | 61% | 87.4% | 92.0% | 96.0% | 17% | 36.4% | 39.7% | **91.6%** |
| 46 | 4,787 | 61% | 86.3% | 92.4% | 95.7% | 14% | 34.6% | 37.6% | **90.4%** |
| 47 | 4,787 | 61% | 85.2% | 90.7% | 95.9% | 18% | 38.0% | 40.5% | **91.8%** |
| 48 | 4,784 | 61% | 87.2% | 92.4% | 95.1% | 17% | 38.3% | 41.6% | **92.6%** |
| 49 | 4,199 | 57% | 85.5% | 91.0% | 96.0% | 20% | 48.1% | 51.5% | **93.1%** |
| 50 | 3,058 | 41% | 93.4% | 96.9% | 96.9% | 24% | 51.4% | 54.3% | **94.4%** |
| 51 | 1,248 | 9% | 85.4% | 92.8% | 90.5% | 14% | 48.4% | 52.3% | **87.8%** |
| 52 | 1,070 | 7% | 82.7% | 87.8% | 88.9% | 11% | 33.0% | 36.3% | **87.6%** |
| 53 | 1,045 | 7% | 81.9% | 91.5% | 89.2% | 8% | 24.4% | 26.5% | **83.7%** |
| **Median** | | | 85.9% | 92.2% | 95.7% | 16% | 37.2% | 40.1% | **91.4%** |

Shares are of the page's handwritten tokens. From print alone the right character is among the eye's sixteen choices for 44% of a page's forms (median).

## Predictions

1. **From stored examples, the page deciding (median at least 97%, every page better than E45's rule): fails.** The median is 95.7% (E45's rule: 92.2%), and 8 of 10 pages are better; samples 51 and 53, which have about 1,100 characters each, are read worse than by E45's rule. On the two development pages the figure had been 97.7% and 98.3%.
2. **From print alone, the page deciding (median at least 88%, every page at least 75%): holds.** 91.4% and 83.7%.
3. **From print alone, E45's rule stays below 50% on every page: fails.** Samples 49, 50, 51 reach 51.5%, 54.3%, 52.3%; the median is 40.1%. The point of the prediction stands (the gain is the rule) but its bar was set too low for the pages with the least handwriting.
4. **No page ends below its first reading: holds**, under both readers.

## Decision

* **The reader reads a hand it has never seen from print alone: yes.**

## What this shows

* The eye, knowing print, can name one handwritten form in seven. That is enough of a start. Half of the page is print, the page is consistent, and the language is known; from those the reader works out what each of the writer's forms is, as a person makes out an unfamiliar hand by reading on.
* The examples of other people's handwriting that E39 to E46 stored are worth little once the page decides: 95.7% with them, 91.4% without. What they buy is the first reading (85.9% against 37.2%).
* Limits of this test. The pages are long, each character has one image per page (a real writer never writes a character the same way twice), and half of each page is print. How many occurrences a form needs is measured after the fact in `forms_analysis.json`.
