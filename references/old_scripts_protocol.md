# E52: an old script, worked out from what is certain (registered protocol)

Registered 30 November 2026, before the test script was written and before any page named below was read. Counted beforehand, without reading: how much of the test page each stage's images cover.

## Observed failure

The rule of [E50](page_length_result.md) trusts the first reading and lets the page decide. In development, on a page of which 57% was in seal script, read from modern print alone (the eye names 7% of seal forms), it read 16% of the seal tokens at first and 32% after: when most of what the eye read is wrong, the contexts it relies on are wrong.

## The one change

Two ways of working a page out, and the page's own judgment between them (`ilm.settle.work_out`).

* **From the first reading:** the rule of E50, unchanged.
* **From what is certain:** nothing the eye read is trusted at the start. Every position showing a form counts as unknown when contexts are read (the count memory backs off past an unknown symbol), so the evidence for a form comes from its shape and from the known symbols around its occurrences. The forms are given their signs a quarter at a time, the surest first (largest gap between best and second-best evidence); each quarter is decided with the earlier ones read and the rest still unknown. Then the rule of E50 runs from that reading.
* **The judgment:** the reading under which the page is more probable (shape of each form's sign once, plus the log-probability of the text) is kept.

## Development (disclosed; not evidence)

Old-script pages were built from development-role and, for two harder pages, training-role images on development text; handwriting from sample numbers 40 to 43; Latin from the faces of E49 and E50 on passages used before. From print alone: seal at 57% of the page 32% to 86%; clerical at 53% 89% to 93%; five other pages (16% to 41% old script) 86–96% to 93–96%; handwriting 92% to 94–96%. From stored examples the change is within 0.6 points either way. On Latin pages the mean share read rose slightly at every length (script and display faces 89.0% to 91.2% at 256 characters).

## Material

* **Old scripts.** The six stages of EVOBC. A page is windows 1,536 to 2,047 of the Chinese test text (never read); every character that has a test-role image in the stage is shown as one such image (the first), the same wherever it occurs, and the rest stands in print and is taken as read. The stage's share of the page: oracle bone 34%, bronze 48%, seal 64%, Spring and Autumn 36%, Warring States 56%, clerical 19%. Shape weight 4. The seal and clerical images are of characters that also stood, in training-role images, on development pages.
* **Handwriting.** Sample numbers 44 to 53 as in [E51](hand_from_print_result.md), on windows 2,048 to 2,559 of the Chinese test text (never read).
* **Latin, for harm only.** The 2,016 pages of E50 (faces used in development; passages not), arm D.

Readers: **print alone** (the eye knows only the printed form of each character) and, for the old scripts, **stored examples** (the eye's stored means, made from training-role images). Each page is read by the rule of E50 and by the change.

## Predictions, fixed now

1. **Old scripts from print alone, with the change:** the median of the six stages is at least 85% of the stage's tokens read, and every stage at least 70%.
2. **The change against E50's rule, from print alone:** no stage is more than 0.5 points lower, and at least one is 20 points or more higher.
3. **From stored examples, with the change:** the median of the six stages is at least 95%, and no stage is more than 1 point below E50's rule.
4. **Handwriting from print alone:** the median page with the change is at least 93%, and at least 1.5 points above E50's rule on the same pages.
5. **Latin, no harm:** for text faces and for script and display faces, at every page length, the mean share read with the change is not more than 0.2 points below E50's.

## Decisions

* **An old script is read from modern print when part of the page is known** if prediction 1 holds.
* **Working the page out both ways replaces the rule in the reader** if predictions 2, 3 and 5 hold.

## What this is not

The pages are modern text with some characters replaced by their old forms. They are not ancient texts, whose language the reader's memory does not hold, and half or more of each page is print. The test measures whether old forms can be worked out from where they stand; it does not read an inscription.

## Resources

CPU only, 2 threads, 4 GB. No training by gradient.
