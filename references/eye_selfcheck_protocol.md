# E43: the reader keeps the reading it finds more probable (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Observed failure

In [E42](eye_consistency_result.md) pooling the evidence of a form's occurrences over a page improves 41 of 47 typefaces and makes six worse, three of them catastrophically. A round of pooling updates every form at once from the previous reading; nothing guarantees that the page as a whole became more probable.

## One change

A number the reader can compute without knowing the answer: for a reading R of a page,

  J(R) = Σ over cells [ β/τ · similarity(cell, R's sign) ] + log-probability of R as text under the frozen count system,

the fit of the shapes plus the probability of the text. After each round of pooling the new reading is kept only if J went up; otherwise the reader stops with the reading it had. Everything else is E42: the eye, the candidates, β, the pooling rule, three rounds at most.

## Test

**Fresh faces (confirmatory).** Open-licence typefaces with Chinese characters that no experiment here has used, fetched from the Google Fonts repository after this protocol is committed; their names are fixed by the list below before any is rendered. A face is used if the file exists and has at least 2,000 of the inventory's Chinese characters: Zen Kaku Gothic Antique, Shippori Mincho B1, BIZ UDPGothic, BIZ UDPMincho, M PLUS 2, M PLUS 1 Code, Kaisei Decol (bold), Gowun Batang, Gowun Dodum, Nanum Gothic, Nanum Myeongjo, Song Myung, Hahmlet, IBM Plex Sans KR, Noto Serif KR, Zen Kaku Gothic New (bold), Zen Maru Gothic (bold), Mochiy Pop P One, Yuji Hentaigana Akari, Dela Gothic One is excluded as already used.

**The 47 faces of E40 and E42 (not blind).** The same comparison, reported separately.

For each face, on the first 512 windows of the test text: tokens read and bits above the canonical text for the first reading, for E42's pooling, and for pooling with the check.

## Predictions, fixed now

1. With the check no face, fresh or not, is read worse than its first reading by more than one point of tokens.
2. On the fresh faces the median share of tokens read with the check is higher than at the first reading by at least one point.
3. On the 47 faces the three collapses of E42 do not happen: each of those faces is read within one point of its first reading.

## Decision

* **The reader gets used to a typeface safely** if predictions 1 and 2 hold.

## Resources

CPU only, 2 threads, 5 GB. No training. Saved face by face.
