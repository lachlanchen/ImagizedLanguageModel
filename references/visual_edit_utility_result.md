# Choosing among more proposed edits reduced exact agreement

The full edit policy matched a recorded human wording on **75 of 256 fresh Wikipedia pages**. Copying the marked sentence matched 90, the frozen neural pointer matched 89, and the earlier rule-based editor matched 91. Against copying, the full policy gained one page and lost 16. Its one-sided paired sign-test probability for improvement was 131,071/131,072 (0.999992). It exceeded the exchanged-context control by 19 matches, passing the five-match requirement. It failed the registered improvement decision. [Protocol](visual_edit_utility_protocol.md) · [Case-level scores and original annotation votes](evidence/edit_utility/score.json)

| Policy | Exact / 256 | Edits / 256 | Exact / 165 requiring change | Edits on those 165 |
|---|---:|---:|---:|---:|
| Full choice over the shortlist | 75 | 79 | 1 | 63 |
| Restricted to the pointer winner or copy | 95 | 29 | 7 | 27 |
| Frozen neural pointer | 89 | 110 | 18 | 90 |
| Copy | 90 | 0 | 0 | 0 |
| Earlier rule-based editor | 91 | 4 | 1 | 4 |
| Full choice with exchanged article context | 56 | 94 | 0 | 59 |

Each page counts once if the entire emitted sequence of pictured words equals any feasible annotation. Ninety pages accepted the original sentence, 165 had only changed feasible wordings, and one had only impossible judgments. All 921 distinct within-page reference strings rendered. The 1,285 original votes comprised 905 revisions, 261 unchanged votes and 119 impossible votes. This endpoint can miss faithful paraphrases. Semantic quality remains unassessed on this panel. [Page, target and vote records](evidence/edit_utility/score.json)

## Where the choices differed

Gains and losses are from the full policy’s perspective. The four all-page columns partition the 256 pages independently for each comparison.

| Comparator | Both exact | Full gain | Full loss | Neither exact | Net | Gain / loss on required changes |
|---|---:|---:|---:|---:|---:|---:|
| Restricted policy | 75 | 0 | 20 | 161 | −20 | 0 / 6 |
| Frozen pointer | 64 | 11 | 25 | 156 | −14 | 0 / 17 |
| Copy | 74 | 1 | 16 | 165 | −15 | 1 / 0 |
| Earlier editor | 74 | 1 | 17 | 164 | −16 | 1 / 1 |
| Exchanged context | 47 | 28 | 9 | 172 | +19 | 1 / 0 |

The full policy kept the original on 102 of the 165 pages requiring change. On 20 of those 102, an exact revision was available on its shortlist. It edited the other 63 required-change pages and matched one. Of the 90 pages accepting copy, it kept 74 and changed 16 to unmatched wordings.

On 71 pages the full and restricted policies chose different outputs from identical proposals and scores. The full policy matched zero of those references and the restricted policy matched 20, including six required changes and 14 accepted originals. Across the whole panel the restricted policy gained seven matches and lost two against copying. This is a descriptive comparison. The preregistered decision applies to the full policy.

An oracle choosing between the two earlier writers’ actual outputs could match 109 pages, including 19 requiring change. Adding copy to that union covered the same 109. The pointer and copy alone covered 108. The original neural shortlists contained a human wording on 126 pages, including 36 requiring change. All 75 full-policy matches were already in the earlier writers’ union. These ceilings describe the recorded outputs and proposals on these pages. [Complete paired transitions and union counts](evidence/edit_utility/score.json)

## First gain, loss and intervention

**First gain against copy.** On *Live & Kicking* (panel index 37, manifest index 556), the model replaced “It” with the programme title and retained both taglines. The frozen pointer and restricted policy made the same replacement. One of four distinct human wordings matched. [Source revision](https://en.wikipedia.org/w/index.php?oldid=803758221)

![Original full-policy output beginning “Live & Kicking used the taglines”](evidence/edit_utility/first_gain.png)

**First loss against copy.** On *Acts of the Apostles* (panel index 17, manifest index 531), the full policy changed the subject “Acts” to “Apostles”. Three of five annotations accepted the original sentence. The other two supplied different revisions. The restricted policy, pointer and earlier editor all retained it. [Source revision](https://en.wikipedia.org/w/index.php?oldid=799508580)

![Original full-policy output beginning “Apostles and the Gospel of Luke”](evidence/edit_utility/first_loss.png)

**First intervention.** On *Red Sea* (panel index 7), the full policy inserted “Sea” into “large sharks to hunt closer to shore”. The restricted policy copied. All four human wordings expanded the description of the attacks, and neither output matched. On *Franco-Prussian War* (panel index 1), the first disagreement with the pointer, both learned policies kept an accepted sentence. The pointer inserted the title inside “Treaty of Frankfurt”. Indices are zero-based. For each of the four cases the archive contains the original page, donor page, exchanged page, all six original answer PNGs and separately rendered human references. [Red Sea revision](https://en.wikipedia.org/w/index.php?oldid=799903318) · [Franco-Prussian War revision](https://en.wikipedia.org/w/index.php?oldid=843517393) · [Original PNGs and reference renderings](evidence/edit_utility/specimens.zip)

## Selection, fit and verification

Calibration used the first 512 admitted development pages, from 483 article components. Four pages had no feasible reference. The fit used 508 pages from 479 components, including 245 pages with no matching candidate. The 7,841 scored alternatives supplied 85 positive, 2,742 negative and 5,014 zero labels for the 356-feature fit. The runner recorded 19.73 seconds for fitting, 32.28 seconds for generation and replay, and a peak of 1,060,840 KiB on one CPU core. These measurements exclude earlier optical training and data preparation. [Registered learning rule](visual_edit_utility_protocol.md) · [Fit and generation code](../scripts/train_edit_utility.py)

The independent manifest traversal selected the first 256 eligible subsequent pages, through index 818 inclusive. It skipped 40 pages from calibration components and 11 repeats of already selected fresh components. Each selected component and normalized article title occurred once in the assessment and was absent from calibration. The ordered source IDs matched the pre-fit roster. The official test remained reserved. [Frozen source roster](evidence/edit_utility/roster.json) · [Choi et al. dataset provenance and licence](decontext_source_qualification_result.md)

The scorer authenticated the output freeze, model and code hashes. It read the actual word images from all 2,048 PNGs, checked every original source against the manifest and verified every cyclic donor and exchanged field. For both contexts it checked shortlist hashes and legal copy spans, recomputed all three decision indices from the ordered scores and compared the selected surfaces with the corresponding outputs. It then joined the human annotations. The independently checked PNGs, decisions and specimen bytes agreed with the freeze. [Scorer](../scripts/score_visual_edit_utility.py) · [Verification tests](../tests/test_score_visual_edit_utility.py) · [Evidence and hashes](evidence/edit_utility/score.json)

With the frozen artifacts and admitted development stores installed, reproduce the evaluation with the authenticated receipt hash.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python3 -m scripts.score_visual_edit_utility --freeze-sha256 11d475da74b688a60075afe42b5f5b814531993f17ac07ff9b6b2d099f8feed9
```
