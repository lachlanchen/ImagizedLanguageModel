# An independent referee's read of the article (3 December 2026)

A reader who had seen none of the project was given `publication/ilm-theory/nature/article.pdf` (24 pages, as built at commit `19426087`) and its sources, and asked for a report as a critical referee of the journal would write it: what would get the paper rejected, every inconsistency, unclear or overclaiming sentences, figure defects, and what is missing. The report is kept here as it came, page numbers as in that build. The revision that answers it is tracked in the task list (revisions A to E) and in the commits that cite this file.

## 1. Weaknesses most likely to cause rejection or major revision

1. **The thesis and the headline result are disconnected (pp. 3–5).** The scale result runs on MiniMind's token IDs; no image enters it. "Meaning images" are embeddings, "learned from a sign's company, not from its picture" (p. 5). Shape lost where it was tested (table 7.667 against pixels 8.985, p. 5; a printed-picture start "was worse", p. 22), and the shape evidence comes from backprop-trained CNNs. Only E59 (clean lines, one face, 1.04M characters) links image to learner. Fix: present three separate results, or show image-to-learner at scale.

2. **The network comparison is uncontrolled (abstract; pp. 3–4; Fig. 5).**
   - There is no held-out text: MiniMind was trained on the slice, and the learner adapts while being scored, in file order where "neighbouring records are alike" (p. 20).
   - Adaptation was worth 0.34–0.98 bits in the paper's own frozen arm (p. 19); the network gets none.
   - One 262,144-character slice and one hobby baseline "trained for about an hour on one graphics card" (p. 17).
   - Quality is not equal: 2.826 against 2.335, 21% more bits.
   - "1,700 times less arithmetic" equates a table probe into 9.9 GB with a multiply-add; elapsed time is 8 CPU-hours against about 1 GPU-hour.
   - This abstract sentence cannot stand without the authors' own registered frozen, held-out, equal-quality test (E79/E66b, "not yet read"). Otherwise reduce it to description.
   - CPU-feasible now: MiniMind with dynamic evaluation or a cache on the slice; time and memory reported beside operations.

3. **"Far signs add" is overstated and contradicted internally (abstract; p. 3; Fig. 4).**
   - The theorem is near-definitional: a linear reading of a sum is a sum of per-sign terms.
   - The measurement is pairwise, over 62–64 coarse classes, predicts only the next sign's class, is unregistered (p. 8) and has no noise estimate.
   - The network gains over 1 bit per token from context beyond 16 tokens (Fig. 5c, 4.54 to 3.24), which the additive field does not recover.
   - "A closing bracket costs it five bits where the network needs one" (p. 19).
   - The attention null (two development designs, local steps, 2^24 tokens) cannot carry "The division also says what should not pay" (p. 3).
   - Fix: state grain and arity in the abstract; add finer-grain and three-sign measurements with noise floors.

4. **Reading is synthetic and has no baseline (pp. 1–3; Fig. 2).**
   - Inputs are pre-cut cells rendered from fonts, with pixel-identical repeats, an in-domain language model and 32,768-character pages.
   - "Handwriting" is "one handwritten image" per character reused across the page, with print neighbours "taken as read" (pp. 14, 18).
   - Medians hide failures: under heavy damage 64% of pages reach 95%, and "lowest heavy page 0%" (p. 15).
   - Needed: a standard OCR engine on the same pages; decipherment by language model alone; real scans and photographs; a different handwritten image at each occurrence; means and failure rates.
   - Ink-equalised coordinates with direction features, and font-unsupervised decipherment, have precedents in the OCR literature that are not cited.

5. **Small-model claims (pp. 2, 5; Fig. 3).**
   - "Does not reach" is 6.088 against 6.078, with no interval, for a CPU-trained transformer with no optimiser, learning rate or seeds reported.
   - The Sumerian network (58,800) has no Methods entry and no table row.
   - "A gain of 20 bits from form alone" (p. 5): a uniform guess over 22,298 characters costs 14.4 bits. The table's 34.5 is therefore a calibration artefact, pixels (14.7) are no better than uniform, and the shape-free count system scores 10.9 in the same panel.

6. **Registration and proof claims exceed practice.**
   - "Every claim was put in a form that could fail" (p. 1), but Fig. 4, Fig. 5c, the attention result and (apparently) the Fig. 5d operation count are unregistered.
   - Parts whose rule failed are carried forward (E64 "Not by the registered rule", E70 "No", p. 10), while the text tallies successes ("All 7").
   - Seven tests reuse tokens 2^25–2^26.
   - "606 results" counts theorems on "a writer that answers a pictured question" (pp. 23–24), which is not in this paper; 39 are unaudited without explanation.

## 2. Inconsistencies

- **Counts against transformer ratio:** p. 2 "in 14 seconds … above 8,765"; Fig. 3b plots that point at 8.7 s; p. 11 "8.7 CPU-seconds, a ratio of 13,886"; Extended Data E11b "more than 950 times".
- **"Count system" on Chinese Wikipedia:** 5.860 (p. 2, col. 1) and 5.405 (p. 2, col. 2), unexplained. English: 2.064 (p. 1) against 1.769 (p. 2).
- **Transformer after one pass:** 7.682 (text, Fig. 3b) against 7.667 (Fig. 3a).
- **Fig. 5a diamond:** it is 3.162 (character learner); the text gives counted views at 3.104 (token learner).
- **Handwriting at first sight:** "the eye names 16%" (p. 1) against 37% in Fig. 2b.
- **Cursive:** 99.78% (Fig. 2b) against 93.2% (Fig. 2c).
- **E49 baselines:** Extended Data gives 99.1/85.5/78.7; Fig. 2b open markers show 97.0/73.5/68.3.
- **Where adding begins:** "sixteen" (abstract, p. 3), "twelve" (p. 20), "about eight" (pp. 20–21).
- **Kinds:** "62 kinds" (p. 3) against sixty-four (p. 8).
- **Copying and the exponent:** p. 2 calls copying "a change of that kind" (a larger exponent); Extended Data E29 says "no … exponent 0.204 against 0.232".
- **What grows with text:** p. 6 says the field is "the one part … whose gain grows with the text"; p. 2 says of copying "its gain grew with the text".
- **Registration:** p. 1 "Each test behind this paper has a protocol" against p. 8 "not a registered test".
- **English corpus:** Methods says "novels of the LAMBADA collection"; p. 13 cites ref. 26 (WikiText), and Figs 2c, S4, S5 show WikiText markup ("@-@", "= = =").
- **Table against pixels:** p. 5 "On average over frequent characters … 7.667 against 8.985" against p. 11 "overall".
- **Dataset:** p. 4 "28,274 Chinese characters with 333,323 images" against p. 11 "333,323 images of 14,513 characters".
- **Historic stages:** p. 1 "fill most of a page" against Extended Data E52 "half the page".
- **Answering:** p. 6 "has not been asked to answer" against p. 22 "Asked to continue a prompt … does not answer".
- **Exact counts:** p. 6 "merged and removed exactly" against p. 7, where counts are "halved", saturating and hashed.
- **Fig. 1a:** "Eight characters in six historical stages", but one cell is empty.
- **Fig. S12a legend:** the labels "view mixer" and "frozen" are swapped.

## 3. Unclear or overclaiming sentences

- **Abstract, "handwriting from print alone":** see weakness 4.
- **Abstract, "pages damaged as a camera damages them":** p. 1 concedes "no photograph from a real camera has been read".
- **Abstract, "propagates nothing backward":** p. 8 says vectors take "one step along the gradient of the readouts' loss" for sixteen signs back.
- **"Reading with nothing trained" / "No weight is trained":** the page rule needs a language model built from in-domain text and many hand-set thresholds (p. 7).
- **p. 1 "One line of 64 characters is page enough (99.3%)":** text faces only; script faces reach 89% (p. 14).
- **p. 3 "The comparison favours the network":** see weakness 2.
- **p. 6 "no typeface lies outside a training set":** capitals-only faces read at 70.3%.
- **p. 4 "mostly in passages that have no twin earlier in the text":** no measurement is shown.
- **Opaque:** "joins them in the exponent by units that each take one step down their own loss" (p. 2); "described to 90% by 11 numbers" (p. 3); "read through gains set by the last sign to take it" (p. 3); "At the size of a small transformer" (p. 1).
- **Vocabulary:** sign, form, kind, view, unit, field, company, join, slice and bar stand in for n-gram, embedding, context mixing, online gradient descent and prequential loss, and are never mapped to them.

## 4. Figures

- **Fig. 6c:** legend text overprints the seal-page bars. Legends in 6a and 6c show doubled swatches.
- **Fig. 5a:** the three "in place" markers sit at different x positions, the last beyond the file's 488M characters. The MiniMind line stops short. Labels use E70/E74.
- **Fig. 5b:** bars start from a 4.1 origin; labels are E-codes; there is no network reference.
- **Fig. 5d:** bars on a log axis starting at 10^3.
- **Fig. 5c:** the legend says "view mixer", a term absent from the main text.
- **Fig. 2a:** labels are about 4 pt and "print (the form" is truncated.
- **Fig. 2b:** group medians sit beside a single face, with no ranges.
- **Fig. 2c:** headings say "after getting used to it"; the legend says "after the page has decided".
- **Fig. 4:** no noise band although the legend invokes noise; the farther sign's position is not given; the axis reads "bits a sign".
- **Fig. 3:** panel letters float as titles; open circles in 3b are unlabelled; the bars in 3c are undefined and belong to the p. 5 section.
- **p. 9:** ref. 26 is stranded under the table. Extended Data rows are out of order and include "P1 pass … P5 untested".
- **Fig. S5:** heading clipped ("by the registere").
- **Fig. S12:** no panel letters.

## 5. Missing or weak for the journal

- Authors, affiliations, corresponding author, contributions, competing interests, acknowledgements.
- A statement on AI-tool use: the availability link points to a branch whose name shows one.
- An archived DOI or commit for data and code; the link is a mutable branch.
- Intervals, n and means beside medians; seeds and hyperparameters for the networks.
- Related work: PPM/CTW/cmix, cache and kNN language models, dynamic evaluation, network-plus-maximum-entropy joint training, classical OCR features, unsupervised OCR. LAMBADA is uncited.
- Terms defined at first use; Extended Data figures; a separate supplement.

Sources of the figure defects named by the referee, under `publication/ilm-theory/nature/figures/`: `fig_mixer.tex` (a legend entry split at a comma), `fig_scale.tex` (marker x positions), `fig_learning.tex` (the 7.667 and 8.742 points), `fig_eras.tex` (legend placement).
