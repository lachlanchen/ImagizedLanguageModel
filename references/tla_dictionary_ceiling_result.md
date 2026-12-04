# Why optical dictionary lookup recovered 43 of 208 unfamiliar lemma occurrences

On 208 pictured words, the attached edition lemma ID was absent from the annotated training fold. The combined dictionary recovered 43 occurrences representing 42 distinct IDs. **For 139 of the 208 occurrences, even a perfect choice among the nearest dictionary spellings could not supply the attached ID.** The ID had no eligible dictionary form in 88 cases. In 51 others the dictionary contained the ID, but a spelling belonging to another ID was strictly closer. These counts use the original retrospective word assessments. The distance calculation and categories were registered after the 43 recoveries were known. [Registration](tla_dictionary_ceiling_protocol.md) · [Original joined assessment](evidence/tla_dictionary_reading_assessment/result.json)

| Position of the attached ID among eligible dictionary spellings | DEV | TEST | Total |
|---|---:|---:|---:|
| No eligible spelling for the ID | 46 | 42 | 88 |
| Its closest spelling was farther than another ID’s spelling | 22 | 29 | 51 |
| It attained the dictionary minimum, which equalled the FIT minimum | 8 | 7 | 15 |
| It attained the dictionary minimum, which exceeded the FIT minimum | 2 | 3 | 5 |
| Dictionary strictly closer than FIT, attached ID tied with other IDs | 3 | 3 | 6 |
| Dictionary strictly closer than FIT, only the attached ID attained the minimum | 24 | 19 | 43 |
| **All occurrences with gold ID outside FIT** | **105** | **103** | **208** |

Of the 43 recoveries, 17 used an exact native spelling (8 DEV, 9 TEST) and 26 used a positive sign-edit distance (16 DEV, 10 TEST). Of the six strictly closer ambiguous cases, four had two possible IDs and two had three. In the equality group, one DEV and three TEST words had a single dictionary ID at the minimum. The other seven DEV and four TEST words had multiple IDs. Where the FIT form was strictly closer, one DEV word had a unique dictionary ID; the other DEV word and all three TEST words had multiple IDs. The receipt includes the entire tied-form and tied-ID count distributions for each category. [Split counts and histograms](evidence/tla_dictionary_ceiling/result.json)

## How much could resolving ties recover?

The ceilings below permit an ideal selector to use the attached ID to resolve dictionary ties. On eligible words the selector must take a nearest dictionary ID. On other words it retains the frozen nearest-FIT answer. Each cell gives the number of correct lemma IDs. The observed exact-only and full rules are included for comparison. [Calculation](../scripts/recount_tla_dictionary_ceiling.py)

| Observed rule or label-assisted ceiling | Outside FIT DEV / 105 | Outside FIT TEST / 103 | All DEV / 330 | All TEST / 331 |
|---|---:|---:|---:|---:|
| Observed nearest-FIT baseline | 0 | 0 | 111 | 114 |
| Observed exact-only dictionary rule | 8 | 9 | 121 | 126 |
| Observed full dictionary rule | 24 | 19 | 139 | 136 |
| Ideal choice when dictionary is strictly closer | 27 | 22 | 145 | 143 |
| Ideal choice when dictionary is closer or equally near | 35 | 29 | 157 | 154 |
| Ideal choice when every word must use the dictionary | 37 | 32 | 143 | 129 |

Strict tie resolution raises the outside-FIT ceiling to **49/208**. Admitting dictionary ties with FIT raises it to **64/208**. Even if the dictionary can be used at any distance, its globally nearest spellings contain the attached ID on only **69/208** occurrences.

Across all 661 words, 126 had a strictly closer dictionary spelling. A further 282 tied the nearest FIT distance, including 183 with multiple nearest dictionary IDs. In that equality group, an ideal mandatory dictionary choice could correct 27 DEV and 25 TEST baseline errors. It would necessarily lose 15 DEV and 14 TEST baseline successes because the correct ID was absent from the nearest dictionary set. Together these yield mandatory ceilings of 288/661 under strict eligibility and 311/661 when equality is admitted. If the ideal selector may also keep the baseline on any eligible word, the respective ceilings are 295 (150 DEV, 145 TEST) and 347 (177 DEV, 170 TEST). These are ceilings conditional on access to the answer, with no demonstrated rule for making that choice at inference. [Eligibility, paired gains and forced losses](evidence/tla_dictionary_ceiling/result.json)

## Native distance witnesses

For Late Egyptian row 929, word slot 3, the nearest FIT spelling and nearest dictionary spelling both lie two sign edits from the query. The attached ID 49180 is one of seven IDs at that dictionary distance. For Late Egyptian row 292, slot 4, the FIT distance is three and the dictionary distance is two. The two dictionary candidates are 24250 (attached) and 31920. For row 276, slot 2, the closest spelling for the attached ID 81770 is three edits away, while eight other IDs reach a dictionary distance of two. These are the first retrospective cases in their respective categories. [Per-word native witnesses](evidence/tla_dictionary_ceiling/words.jsonl.gz)

The witness ledger records each focal PNG and line PNG digest, the ordered tile identities, the first closest FIT occurrence, all globally nearest dictionary form indices and their ID union, and a closest addressed dictionary spelling for the attached ID whenever available. A full dynamic-programming implementation and RapidFuzz agreed on all **14,743,647** unrestricted distances for 639 distinct focal spellings against 23,073 distinct forms in the combined banks. All 661 tuples of observed baseline, exact and full decisions matched the native production releases. The source and dictionary share an Egyptian lexicographic tradition. These measurements describe exact editorial IDs on already assessed images. [Frozen native pictures](evidence/tla_dictionary_reading/pixels.zip) · [Verification receipt](evidence/tla_dictionary_ceiling/result.json)
