# Selecting between two frozen WikiSplit writers

On 1,024 training-only sources, a selector that knew the reference could recover 121 complete revisions from the two writers’ existing outputs. Always using the boundary writer recovered 107. The registered source-only rule also recovered 107. It selected the opening-choice writer on just two pages, one in each block, and neither writer matched the reference on either page. The rule gained zero exact answers and lost zero against the boundary writer (paired p = 1). It missed the registered requirement for a gain in both blocks. [Protocol](opening_choice_routing_protocol.md) · [Result receipt](evidence/opening_choice_routing/result.json)

| Complete two-clause match | First 512 | Next 512 | All 1,024 |
|---|---:|---:|---:|
| Both writers exact | 44 | 25 | 69 |
| Only opening-choice exact | 11 | 3 | 14 |
| Only boundary exact | 16 | 22 | 38 |
| Neither exact | 441 | 462 | 903 |
| Opening-choice writer | 55 | 28 | 83 |
| Boundary writer | 60 | 47 | 107 |
| Registered source-only rule | 60 | 47 | 107 |
| Either whole output exact | 71 | 50 | 121 |

The source-only score carried some information about **which writer won when exactly one was right**. A choice-only success ranked above a boundary-only success in 408 of 532 cross-page pairs, counting ties at half credit (AUC 0.767). The block values were 133/176 (0.756) and 49/66 (0.742). Only three pages in the second block were choice-only successes. These pair counts reuse pages. The ranking result gives a reason to study source-only selection. The fixed cutoff of 0.15 captured none of the 14 possible gains. The two writers produced identical PNGs on 420 pages. [Frozen scores and choices](evidence/opening_choice_routing/predictions.jsonl.gz) · [Page-level reference matches](evidence/opening_choice_routing/scores.jsonl.gz)

Opening-choice matched 307 first clauses and 128 second clauses. Boundary matched 312 and 173. Considering each clause on its own, at least one writer matched 380 first clauses and 191 second clauses. The complete-answer ceiling of 121 requires both clauses to come from the same writer on a given page. All 1,024 references were scorable. Exact ink equality measures agreement with one observed revision. Grammaticality and preservation of meaning on these pages remain unassessed. [Metric breakdown](evidence/opening_choice_routing/result.json)

## Cohort and verification

The roster begins after both training cutoffs, WikiSplit raw train rows 65,549 and 100,000. Rows 100,001–101,032 supplied 1,032 candidates. Two overlapped a previous WikiSplit revision collection, three overlapped DiscoFuse training families, and three repeated an admitted source. Exclusions used both native word ink and normalized text. The final blocks end at rows 100,517 and 101,032. This establishes source-level separation from the recorded fit and evaluation populations. Previous corpus searches screened the release, and articles can recur. [Source roster, exclusions and checkpoint hashes](evidence/opening_choice_routing/freeze.json)

Registration commit `67de887c` preceded source selection. Commit `92209be3` froze both answers on every page, the source-only decisions, and their checksums before reference access. A scoring-only correction and two fixture checks preceded scoring in `3fcaa46b`. The scorer authenticated the original generation script from the freeze commit and decoded the saved PNGs. A separate count comparing each saved output hash directly to its rendered reference hash reproduced every joint match, and direct pair enumeration reproduced all three AUCs. Preparation and inference took 84.4 seconds, reference scoring 6.2 seconds. Each used one CPU core and one native computation thread. Peak RSS across those stages was 1.53 GiB. [Audit code](../scripts/audit_opening_choice_routing.py) · [Source and answer PNGs](evidence/opening_choice_routing/answers.zip)

Source revisions credit Wikipedia contributors via WikiSplit, compiled by Jan A. Botha, Manaal Faruqui, John Alex, Jason Baldridge and Dipanjan Das. The archive contains native renderings of source text and machine-generated revisions under CC BY-SA 4.0. [Dataset](https://github.com/google-research-datasets/wiki-split) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
