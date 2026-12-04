# Reading spelling, base and affix from printed dictionary headwords

The printed-word reader recovered the complete head, base and position-marked affix on **18/26 DEV requests (69.2%) and 22/43 TEST requests (51.2%)** whose head spellings were absent from its optical training targets. Both exceed the registered threshold of half the eligible requests. Equal weighting of lexical families gives 72.0% and 49.0%, respectively. On TEST, one fewer correct answer would have missed the request-level threshold. Ordinary greedy decoding, beam decoding and probability pooling returned the same head and morphological analysis on **all 206 distinct original crops**. Pooling yielded zero gains and zero losses, with paired 95% family-bootstrap intervals of [0, 0] on both splits. [Assessment protocol](printed_head_assessment_protocol.md) · [Result](evidence/printed_head_assessment/result.json) · [Independent recount](evidence/printed_head_assessment/recount.json)

## Accuracy on covered requests

Each request has one recorded base and marked affix. The primary count takes the first available crop in the fixed order Jin root volume, Jin affix volume, then Ayto. Separate requests can attach different analyses to the same spelling. “Joint” uses the trained morphology rules on the returned spelling. The literal control permits only literal stripping rules on the same greedy spelling. The canonical control feeds the correct typeset head to the original joint reader. [Canonical comparison](derivative_head_assessment_result.md) · [Individual grades](evidence/printed_head_assessment/rows.jsonl.gz)

| Original request subset | Requests | Exact head | Exact base and affix, joint | All three, joint | All three, literal | All three, canonical joint |
|---|---:|---:|---:|---:|---:|---:|
| DEV, optically unseen | 26 | 26 | 18 | 18 | 13 | 18 |
| TEST, optically unseen | 43 | 42 | 22 | 22 | 14 | 22 |
| DEV, optically seen | 46 | 46 | 35 | 35 | 25 | 35 |
| TEST, optically seen | 57 | 57 | 40 | 40 | 24 | 40 |
| DEV, all covered | 72 | 72 | 53 | 53 | 38 | 53 |
| TEST, all covered | 100 | 99 | 62 | 62 | 38 | 62 |

On the unseen subset, the joint reader gained five complete DEV answers and eight TEST answers over literal stripping, with zero losses on either split. Paired differences with equal family weights were +20.0 percentage points on DEV (95% interval +4.0 to +36.0) and +18.1 points on TEST (+7.1 to +31.0). These percentile intervals resample whole families 10,000 times. Of the requests also outside the previously surveyed word graph under the whole-family exclusion, the joint reader recovered 7/10 DEV and 6/8 TEST analyses. Among the remaining graph-exposed requests it recovered 11/16 and 16/35. [Paired tables, exposure strata and spelling–morphology cross-tabs](evidence/printed_head_assessment/tables.json)

## Original book coverage

Qualifying crops exist for 72/699 DEV requests across 62/454 families and 100/811 TEST requests across 77/480 families. The optically unseen portion contains 26 distinct heads across 25 DEV families and 40 across 35 TEST families. Of the 46 optically seen DEV requests, 45 used a normalized image found in real optical training and one had synthetic spelling exposure alone. All 57 optically seen TEST requests used a normalized image found in real optical training. The named training and earlier evaluation rosters have explicit spelling and image flags. Other past exposure remains unresolved. [Independent enrollment](evidence/printed_head_assessment/reservation.json) · [Source audit and original editions](printed_derivative_heads_result.md)

| Book | DEV spelling | DEV all three | DEV all three, optically unseen | TEST spelling | TEST all three | TEST all three, optically unseen |
|---|---:|---:|---:|---:|---:|---:|
| Jin root | 39/39 | 34/39 | 6/6 | 64/64 | 46/64 | 11/16 |
| Jin affix | 24/24 | 17/24 | 6/6 | 32/32 | 21/32 | 5/9 |
| Ayto | 23/23 | 11/23 | 9/17 | 26/27 | 11/27 | 8/23 |

The book rows count every book–request observation. TEST Ayto contains 24 distinct head crops for 27 requests and spells 23/24 distinct heads correctly. Thirteen DEV heads and 21 TEST heads appeared in multiple books, with consistent spelling predictions across those appearances. The assessment retained all 209 observations and every abstention. The count of archived images is 206 because three TEST observations reuse a crop for another analysis. [Enrollment with original pages and rectangles](evidence/printed_head_assessment/observations.jsonl.gz)

## What changed in actual entries

The first unseen DEV gain over literal stripping was **analgesic**, Jin root p. 461. Both routes spelled it correctly. The joint reader returned *analgesia* and *-ic*, and the literal reader abstained. The first unseen TEST gain was **skipper**, Ayto p. 470. The joint reader gave *skip* and *-er* against literal *kipper* and *s-*. A second request for the same printed head records *ship* and *-er*. The joint reader missed that request. A head-only crop provides the same evidence for both. [Source-ordered specimens, image addresses and rules](evidence/printed_head_assessment/specimens.json)

Across all covered requests, the first DEV and TEST gains over literal stripping were **malicious** (Jin affix p. 309, *malice* and *-ious*) and **negotiator** (Jin root p. 485, *negotiate* and *-or*). The first TEST loss was **reassurance** (Jin root p. 492). The joint reader returned *reassure* and *-ance*. The literal reader matched the recorded *assurance* and *re-*. DEV had no loss. Neither split had a pooling gain or loss to illustrate. [Transition records](evidence/printed_head_assessment/specimens.json)

The sole optical miss was **newel**, Ayto p. 360, entry 4185. All three decoding routes read *newvel* and the morphology reader abstained. With correct spelling supplied, the canonical reader returned *el* and *new-* for a request recording *new* and *-el*. On all 206 crops the saved frame weights and integer candidate masses certify the winning spelling and pooled analysis against the remaining CTC probability mass. The *newvel* decision therefore illustrates a certified model preference for an incorrect spelling. [Native predictions and frame-weight seal](evidence/printed_head_reading/freeze.json)

The assay measures exact agreement with the morphological fields already present on these derivative requests. The retained book pages cover a minority of the original cohort, and several forms admit competing recorded analyses. Whole derivative meanings and free definitions require separate evidence. Public records retain edition locations and hashes for the original privately held images. A second calculation read the original book and native output ledgers and reproduced all 1,254 route-by-observation grades, including both canonical controls. [Recount](evidence/printed_head_assessment/recount.json) · [Scoring implementation](../scripts/score_printed_head_reading.py)
