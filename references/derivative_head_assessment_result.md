# Recovering a derivative’s supplied base and affix from its headword image

The joint spelling-rule reader recovered the catalogue’s base and position-marked affix for **280 of 349 DEV requests (80.2%)** and **310 of 384 TEST requests (80.7%)** after the registered prior-exposure exclusion. It passed the greater-than-50% threshold and both paired comparisons on each split, qualifying it for a separate definition-writing experiment. The older program beat its nearest-answer comparator but recovered 27.5% and 32.8% of the analyses. Complete derivative-definition meaning was outside this assessment. [Joint protocol](pictured_head_analysis_protocol.md) · [Older reader protocol](derivative_head_only_protocol.md)

## Exact input recovery

Each entry below counts exact base **and** exact affix. An unresolved tie, missing field or incorrect position marker loses joint credit. The clean cohort excludes an entire family when a head or base matches a lexical head or target in the older reader’s training or development graph, using literal spelling or its 32-pixel representation. The overlap cohorts contain 350 DEV and 427 TEST requests. [Exposure receipt](evidence/derivative_head_exposure/result.json)

| Cohort | Requests | Families | Joint rules | Literal rules | Older program | Nearest |
|---|---:|---:|---:|---:|---:|---:|
| DEV clean | 349 | 267 | 280 | 203 | 96 | 0 |
| TEST clean | 384 | 276 | 310 | 227 | 126 | 0 |
| DEV overlap | 350 | 187 | 285 | 238 | 139 | 12 |
| TEST overlap | 427 | 204 | 338 | 267 | 155 | 18 |
| DEV all | 699 | 454 | 565 | 441 | 235 | 12 |
| TEST all | 811 | 480 | 648 | 494 | 281 | 18 |

On clean DEV, the joint reader recovered 282 bases and 286 affixes, with 33 abstentions. On clean TEST it recovered 313 bases and 324 affixes, with 31 abstentions. Its predicted base and affix required more than literal stripping on 102 DEV and 106 TEST replies, including 85 and 89 exact recoveries. Literal rules abstained on 113 and 121 clean requests. The public ledger retains partially correct fields from all four arms, including when the older reader withheld the other field. [Full scores](evidence/derivative_head_assessment/result.json) · [Addressed rows](evidence/derivative_head_assessment/rows.jsonl.gz)

| Clean comparison | DEV gains / losses | DEV difference, percentage points [95% interval] | TEST gains / losses | TEST difference, percentage points [95% interval] |
|---|---:|---:|---:|---:|
| Joint minus literal | 85 / 8 | +23.22 [17.79, 28.93] | 89 / 6 | +22.10 [17.15, 27.08] |
| Joint minus older program | 187 / 3 | +54.58 [48.78, 60.57] | 191 / 7 | +46.79 [40.96, 52.58] |
| Older program minus nearest | 96 / 0 | +27.69 [22.66, 32.79] | 126 / 0 | +34.52 [29.34, 39.91] |

Gains and losses count requests. The differences give each family equal weight after averaging its paired row differences. The percentile intervals use 10,000 paired family draws with the registered split seeds. All 1,510 held base spellings were absent from the 5,329 distinct bases in the 7,754-row joint training fold. Membership in the WordNet word index was available to the joint and literal rules. Five repeated TEST head images and two repeated DEV head images each carry two distinct catalogue analyses; all seven occur in excluded families. The four readers returned identical records for repeated copies of a given image. [Training conventions](pictured_head_analysis_fit_conventions.md) · [Case and stratum counts](evidence/derivative_head_assessment/result.json)

## First clean transitions in original source order

| Comparison | DEV first gain | DEV first loss | TEST first gain | TEST first loss |
|---|---|---|---|---|
| Joint against literal | *drippily* → drippy, -ly; literal abstained | *abranchiate* → abranchial, -ate; catalogue branchiate, a- | *educator* → educate, -or; literal abstained | *radiobiologist* → radiobiology, -ist; catalogue biologist, radio- |
| Joint against older program | *drippily*; older base drippi | *inexplicitness* → explicitness, in-; catalogue inexplicit, -ness | *educator*; older base educat | *glamourization* → glamourize, -ation; catalogue glamour, -ization |
| Older program against nearest | *inexplicitness* → inexplicit, -ness; nearest base overexplicit | No loss | *sidesplittingly* → sidesplitting, -ly; nearest base admitting | No loss |

An alternative morphological analysis can be linguistically plausible while missing the supplied fields, as *radiobiologist* illustrates. Each original head crop is stored as its SHA-256 followed by `.png` in the head archive. Each ledger arm gives the corresponding response strip hashes. An abstaining joint or literal reader can have no strip. [Original heads](evidence/derivative_head_only/heads.zip) · [Native response strips](evidence/derivative_head_replay/images.zip) · [Source-ordered transitions](evidence/derivative_head_assessment/result.json)

## Page and dictionary verification

The independent scorer authenticated 23 native release bindings, both output ledgers, the head archive, the source-only exposure ledger and the optical replay receipt. It compared all 1,503 distinct cropped images with the original head cells. For each supplied base it checked the first WordNet 3.0 sense by noun, verb, adjective, adverb priority and original index order, verifying the byte offset, rank, POS and full displayed base wording. For all **2,694 exact method–request results**, the returned head, base and affix and the independently indexed base wording rendered the original compound source PNG byte for byte. The experiment used the public request fields for verification; no held derivative definition or meaning ballot was accessed. WordNet 3.0 is credited to Princeton University and morphology to English Wiktionary contributors via Kaikki. [Source protocol and licensing](affix_definition_data_protocol.md) · [Native freeze](evidence/derivative_head_only/freeze.json) · [Independent scoring implementation](../scripts/score_derivative_heads.py)
