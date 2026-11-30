# E52 result: an old script, worked out from what is certain

Protocol: [old_scripts_protocol.md](old_scripts_protocol.md), registered before the test script and before any of its pages was read. Evidence: `references/evidence/e52_old_scripts/result.json`. Script: `scripts/e52_old_scripts.py`; the change is `ilm.settle.work_out`. Pages: modern Chinese test text that nothing had read, in which every character with a test-role image in the stage (or in the handwriting sample) is shown as one such image and the rest stands in print.

**Both decisions fail by their registered bars; the change itself is large. Knowing only modern print, where the eye reads 3.8% of the old forms at first sight, the reader reads a median of 83.5% of the old-script tokens across the six stages (lowest 77.2%); the prediction was 85%. The rule of E50 alone reads 61.7%: on the three stages that fill about half the page or more it stays at 21–39%, and working the page out from what is certain takes them to 77–84%. Predictions 1, 2, 3 and 4 each miss a bar; prediction 5 (no harm on Latin) holds.**

## Old scripts

Share of the stage's tokens on the page read. "E50" is the rule of E50 (trust the first reading, let the page decide); "both ways" adds the change and keeps the reading under which the page is more probable.

| Stage | Share of the page | Forms | Print alone: forms the eye names | first | E50 | both ways | Stored examples: first | E50 | both ways |
|---|---|---|---|---|---|---|---|---|---|
| oracle bone | 34% | 667 | 1% | 1.9% | 84.3% | **82.7%** | 59.8% | 92.0% | 92.0% |
| bronze | 48% | 943 | 1% | 3.2% | 39.2% | **81.8%** | 60.2% | 90.1% | 90.0% |
| seal | 64% | 1,847 | 6% | 14.8% | 28.8% | **84.4%** | 68.0% | 85.3% | 88.8% |
| Spring and Autumn | 36% | 557 | 1% | 3.9% | 84.3% | **84.8%** | 36.4% | 88.3% | 88.4% |
| Warring States | 56% | 1,333 | 2% | 3.8% | 20.8% | **77.2%** | 35.5% | 55.4% | 80.7% |
| clerical | 19% | 390 | 16% | 36.5% | 93.9% | **94.0%** | 63.1% | 94.3% | 94.4% |
| **Median** | | | | 3.8% | 61.7% | **83.5%** | 60.0% | 89.2% | 89.4% |

## Handwriting from print alone (a second page)

| Sample | Handwritten share of the page | first | E50 | both ways | kept |
|---|---|---|---|---|---|
| 44 | 74% | 34.2% | 42.1% | **89.5%** | surest first |
| 45 | 74% | 35.8% | 50.9% | **91.3%** | surest first |
| 46 | 74% | 34.1% | 41.2% | **90.9%** | surest first |
| 47 | 74% | 40.4% | 51.9% | **90.8%** | surest first |
| 48 | 74% | 39.4% | 51.7% | **89.7%** | surest first |
| 49 | 69% | 49.2% | 87.9% | **91.6%** | surest first |
| 50 | 51% | 49.3% | 86.3% | **85.6%** | surest first |
| 51 | 13% | 46.1% | 87.2% | **81.4%** | surest first |
| 52 | 11% | 33.5% | 78.8% | **81.3%** | surest first |
| 53 | 11% | 26.8% | 81.3% | **80.6%** | surest first |
| **Median** | | 37.6% | 65.3% | **89.6%** | |

On the page of [E51](hand_from_print_result.md) the rule of E50 read these samples at a median of 91.4%. On this page it reads 65.3%: whether it works depends on the page, and the change removes most of that dependence.

## Latin, for harm (the 2,016 pages of E50; mean share read, E50 / both ways)

| | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| text | 99.3% / 99.6% | 99.4% / 99.5% | 99.5% / 99.6% | 99.5% / 99.6% | 99.7% / 99.7% | 99.7% / 99.7% |
| script or display | 73.6% / 80.4% | 81.2% / 86.2% | 88.0% / 91.4% | 90.8% / 92.6% | 95.7% / 97.9% | 97.3% / 98.7% |

The way from what is certain was kept on 296 of 2,016 pages.

## Predictions

1. **Old scripts from print alone, both ways (median at least 85%, every stage at least 70%): fails.** Median 83.5%; lowest 77.2%.
2. **Against E50's rule, from print alone (no stage more than 0.5 points lower; at least one 20 points higher): fails.** bronze, seal, Warring States gain 43, 56, 56 points; oracle bone is 1.6 points lower.
3. **From stored examples, both ways (median at least 95%; no stage more than 1 point below E50's rule): fails.** Median 89.4% (E50's rule 89.2%); largest loss 0.1 points, largest gain 25.3.
4. **Handwriting from print alone (median at least 93%, at least 1.5 points above E50's rule): fails.** Median 89.6%, 24.3 points above.
5. **Latin, no harm (no mean more than 0.2 points lower): holds.** No mean is lower; the smallest gain is 0.04 points, and the script and display faces gain 1.4 to 6.8 points.

## Decisions

* **An old script is read from modern print when part of the page is known: no, by the registered bar** (median 83.5% against 85%).
* **Working the page out both ways replaces the rule in the reader: no, by the registered rule.** It is available in the tool as an option and is not the default.

## What this shows

* When the eye can read almost nothing of a script, trusting its first reading poisons the contexts. Starting from what is certain (the print on the page), committing the surest forms first and treating the rest as unknown works where the other way fails: three stages go from a fifth or a third read to about four fifths.
* The judgment between the two ways by the page's probability is imperfect. It kept the less accurate reading on one stage, by 1.6 points.
* Development pages were easier than the test pages: less of each development page was in the old script (16–41% against 19–64%), and the bars were set from them. Predictions 1, 3 and 4 failed for that reason.
* These are modern sentences with old forms put in. The test shows that a form can be worked out from where it stands, with nothing but print to go on. It does not read an inscription.
