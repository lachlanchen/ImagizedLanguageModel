# E46: getting used to one person's handwriting (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Observed

With the reader's own page average as the base rate, pooling a form's occurrences over a page makes 57 of 58 typefaces read better ([E45](eye_page_rate_result.md)). A typeface repeats a character exactly. So does a person's hand in this data: the handwriting set holds, for each character, one image per sample number. A page written with one sample number throughout shows the same image wherever a character recurs, as a typeface does. Real handwriting in E39 and E40 was a page of mixed samples (86–89% of tokens with context) and had nothing to pool.

## One change

The page is written in one sample number, and after the first reading the reader gets used to it by the E45 rule (three rounds). Everything else is as in E40's reading of handwriting: the eye with pose; prototypes are the canonical cells and the stored means of the training samples (numbers 0–39) and of the historic stages; β chosen on a development page written in sample number 40.

## Test

Sample numbers 44 to 53, each as one page: the first 512 windows of the test text, a token shown in that sample's image of its character where it has one and in print otherwise. For each: the share of the handwritten tokens read and bits above the canonical text, at the first reading and after getting used to the page. Whether a sample number is one writer is not documented; what matters here is that a character's image repeats.

## Predictions, fixed now

1. Every one of the ten pages is read at least as well after getting used to it as at first, to within half a point of tokens.
2. The median page gains at least two points.
3. The median page is read within 0.50 bits of the canonical text after getting used to it (the bar that mixed handwriting missed in E33 and E39).

## Decision

* **The reader gets used to a hand** if predictions 1 and 2 hold.

## Resources

CPU only, 2 threads, 5 GB. No training. Saved page by page.
