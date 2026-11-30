# E41 result: calibrated similarities and a first rule for getting used to a page

Protocol: [eye_adaptation_protocol.md](eye_adaptation_protocol.md), registered before the code. Evidence: `references/evidence/e41_eye_adaptation/result.json`. Script: `scripts/e41_eye_adaptation.py`.

**The decision fails. The rule this test registered for getting used to a page (add up the in-context probabilities of each candidate over a form's occurrences) was known to be wrong before the run finished: it counts a sign's base rate at every occurrence. The run was completed to record that. Two of three predictions fail.**

| Reader, 47 faces never scored before E40 | Median share of tokens read | Faces within 0.20 bits of the canonical page |
|---|---|---|
| E40 (weight of shape from a grid) | 94.1% | 11 |
| A. Calibrated (one temperature, 0.0122, from development cells) | 90.8% | 12 |
| B. Page consistency by summed probabilities | 94.0% | 9 |
| A and B | 94.7% | 10 |

* **Prediction 1** (median at least 98% and 35 faces within 0.20 bits): **fails**, 94.7% and 10.
* **Prediction 2** (consistency gains five points where E40 read under 93%): **fails**, 2.8 points on those 22 faces (2.1 with calibration).
* **Prediction 3** (with calibration, handwriting from stored means within 0.50 bits): **holds**, 0.338 bits (0.303 to 0.369); 92.9% of handwritten tokens read (E39: 86.1%).

**Decision. The reader gets used to a typeface: no.**

What it shows:

* A temperature fitted on development cells is too sharp for faces it has not seen: the calibrated reader is 3.3 points below the grid-chosen weight on print. On handwriting, where development and test are the same kind of writing, calibration is worth 6.8 points.
* Adding up probabilities counts the prior once per occurrence, so a frequent sign wins a form that occurs often. [E42](eye_consistency_result.md) divides by the base rate; [E45](eye_page_rate_result.md) takes the base rate from the page and meets all its predictions; [E49](page_decides_protocol.md) uses both sides of each sign.
