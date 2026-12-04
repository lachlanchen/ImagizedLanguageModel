# Reading unfamiliar Egyptian spellings with two pictured dictionaries

Adding the 2018 and 2025 TLA dictionaries to the nearest-spelling reader recovered **275/661 edition lemma IDs** on unfamiliar pictured words, up from **225/661**. Across the two previously assessed cohorts, the dictionary gained 57 correct readings and lost seven. It recovered the edition label on **43 of 208 occurrences** whose lemma ID was absent from the fitted model, spanning **42 distinct IDs**. The unit of assessment is an edition lemma at one marked word. [Registered rule](tla_dictionary_reader_protocol.md) · [Joint source-only release](evidence/tla_dictionary_reading/freeze.json) · [Per-word ledger](evidence/tla_dictionary_reading_assessment/scores.jsonl.gz)

| Unfamiliar pictured words | Development | Test | Combined |
|---|---:|---:|---:|
| Word occurrences | 330 | 331 | 661 |
| Nearest training spelling correct | 111 | 114 | 225 |
| Full dictionary rule correct | **139** | **136** | **275** |
| Exact dictionary matches only, with nearest fallback | 121 | 126 | 247 |
| Reassigned dictionary IDs, with nearest fallback | 102 | 106 | 208 |
| Eligible for a dictionary suggestion | 56 | 49 | 105 |
| Suggested ID changed from nearest | 52 | 42 | 94 |
| Full rule gains / losses against nearest | 33 / 5 | 24 / 2 | 57 / 7 |
| Correct on IDs absent from training | 24 / 105 | 19 / 103 | 43 / 208 |

The dictionary could supply a lemma when its closest pictured spelling was strictly closer than the nearest training spelling and every tied dictionary entry agreed on the ID. It returned the same ID as the baseline on 11 of the 105 eligible occurrences. Another 21 had a closer dictionary spelling with conflicting IDs. The remaining 535 had no strictly closer entry. All four decisions agreed on all 2,578 familiar-word occurrences. Across all 3,239 positions on 522 lines, the full rule recovered 2,421 IDs and nearest spelling recovered 2,371. [Eligibility, strata and all paired counts](evidence/tla_dictionary_reading_assessment/result.json)

## How much did approximate matching contribute?

| Eligible dictionary suggestions | Development gains / losses vs nearest | Test gains / losses vs nearest | Combined correct, full / nearest |
|---|---:|---:|---:|
| Identical pictured form (20 DEV, 17 TEST) | 13 / 3 | 12 / 0 | 30 / 8 of 37 |
| Positive sign-edit distance (36 DEV, 32 TEST) | 20 / 2 | 12 / 2 | 37 / 9 of 68 |

Exact matches recovered 17 of the 43 previously unavailable lemma occurrences. Positive-distance suggestions accounted for the other 26. The attached ID existed somewhere in the combined dictionary for 120 of the 208 unavailable occurrences. Across all 105 eligible words, the genuine dictionary supplied 67 correct readings and the fixed reassignment of IDs supplied zero. The reassigned control’s 208 correct answers came from the shared fallback. [Fitted inventory and earlier assessment](tla_open_form_assessment_result.md) · [Paired results](evidence/tla_dictionary_reading_assessment/result.json)

## First gain and loss in each cohort

The examples follow publisher order. Distances count single-sign insertions, deletions and substitutions. Each of the four cases had exactly one closest dictionary spelling and one ID among its entries. The archive contains the original full line, focal crop and a rendering of the addressed dictionary spelling for each case. [Native specimens](evidence/tla_dictionary_reading_assessment/specimens.zip) · [Entry addresses and all ties](evidence/tla_dictionary_reading_assessment/specimens.json)

| Cohort and transition | Word address | Edition ID | Nearest training ID | Dictionary ID | Distance to training / dictionary |
|---|---|---:|---:|---:|---:|
| DEV gain | Earlier Egyptian 1410, word 0 | 709513 | 28550 | 709513 | 1 / 0 |
| DEV loss | Earlier Egyptian 3749, word 2 | 69300 | 69300 | 69330 | 1 / 0 |
| TEST gain | Earlier Egyptian 3870, word 3 | 126990 | 138920 | 126990 | 4 / 3 |
| TEST loss | Late Egyptian 298, word 0 | 77640 | 77640 | 77700 | 2 / 1 |

The first development loss shows a limit of exact optical agreement. Both dictionary editions attach ID 69330 to 𓅓𓏏𓏏𓀐, while the edition attached ID 69300 to the pictured word in that sentence. In the first test gain, ID 126990 appeared in both dictionaries at distance three and matched the edition label. [2018 dictionary](tla_dictionary_spelling_result.md) · [2025 dictionary](tla_lemma_spellings_2025.md)

Both split archives and all 3,239 baseline record hashes matched the earlier frozen release before the label join. A separate join by occurrence ID recovered the arm counts, distance transitions and unavailable-label results. All twelve specimen images were checked against the original line or the addressed dictionary tiles. The cohorts had already been assessed, and the dictionaries and annotations share an editorial tradition. The separate historical-carrier registration retained nine eligible components per split, below its replication minimum. Generalization to new carriers and complete sentence translation remain unmeasured here. [Assessment code](../scripts/assess_tla_dictionary_reading.py) · [Carrier qualification](tla_carrier_word_result.md)
