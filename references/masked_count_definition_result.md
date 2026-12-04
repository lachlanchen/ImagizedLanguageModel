# Writing a pictured definition in a learned word order

On 44 new English derivatives with independently verified meanings, a counted writer filled the most confident blank on a word canvas first. Two masked model readers credited 11 complete definitions. Filling the same predicted length strictly left to right earned 12. The earlier autoregressive count writer earned 16 from the primary reader and 17 from the second. The registered comparison therefore retains the autoregressive writer as the reference for free generation. [Assessment and paired intervals](masked_count_definition_assessment_result.md) · [Prespecified comparison](masked_count_definition_protocol.md)

| Whole meanings on verified families | Development, 22 | Test, 22 |
|---|---:|---:|
| Confidence-first canvas, both readers | 2 | 9 |
| Left-to-right canvas, both readers | 2 | 10 |
| Autoregressive, primary / second reader | 5 / 5 | 11 / 12 |

Each request pictured a headword absent from WordNet, its attested base and affix, and the first indexed WordNet sense of the base. The 48 families were selected before checking the publisher's derivative definitions. Four lacked a verified standalone meaning. The two readers independently saw the original source, eligible meanings and one anonymous response at a time. They agreed on 84 of 89 distinct visible grades. Prior exposure to publicly available dictionary entries in model pretraining is unknown. The judgments apply to English derivatives supplied with these clues. [Source qualification](masked_count_definition_data_result.md) · [Review design](masked_count_definition_assessment_protocol.md)

## What the writer learns from pixels

The fit reads native glyph cells, groups them into words at spaces and counts literal word images and addresses of words it can copy from the pictured page. It learns the distribution of definition lengths by affix. At each blank, it combines counts for the position and its already visible neighbours. When several actions would print the same word image, their probabilities add. Once a word is written it can supply evidence to either side. The tables contain 106,454 fitted word positions from 13,018 WordNet definitions across 7,754 training requests. One 63-word definition exceeded the 47-word training limit. Counting took 15.61 CPU seconds on one core. The compressed tables occupy 2,611,113 bytes. [Fit receipt](../models/masked_count_definition/fit.json) · [Model and commands](../models/masked_count_definition/README.md)

On 35 of 48 pages the adaptive writer committed a word before a blank to its left. In 70 decisions a word already stood immediately to the right. Hiding only that word at the same position and history changed the chosen word 35 times on 15 pages. Changing the fill order changed the final answer image on 17 pages. For *overdoubting*, “doubting excessively” earned whole credit where the autoregressive “marked by or given to doubt” missed the degree. For *walkwayed*, “filled with walkway” lost credit against the left-to-right “having a walkway”. All 11 credited adaptive replies used whole wordings absent from training, the source fields and the verified references. Ten included a word absent from the training definitions and available on the supplied page. [Intervention and original pixels](evidence/masked_count_right_context/result.json) · [Scored responses](evidence/masked_count_definition_assessment/specimens.json)

## Probability of a complete word canvas

Under three hypotheses, the product of observed conditional word probabilities gives the probability of a completed canvas. The model draws a length, chooses each blank position deterministically from visible content, and draws its word from a normalized distribution. A finished canvas then determines one reveal history. Its probability includes the length mass and the probability of each reference word along that history. The most likely word at each step can still produce a lower-probability whole answer than a different sequence of choices. A scoped Lean kernel check and an independent replay on 34 training senses verified the construction and the actual predictor. [Proof and measured numerical agreement](masked_count_reveal_likelihood.md) · [Lean source](../formal/ilm_theory/IlmTheory/MaskedReveal.lean)

The initial model gave positive length probability to all 46 verified reference senses, but could spell every reference word in only two. A retrospective extension reserves 1/64 of the probability at each position for an existing character spelling model. Both fill orders then assigned finite probability to all 46. Every one of the 96 greedy answers, stops and fill orders stayed identical. The original meaning grades transfer on those matching outputs. [Original support audit](evidence/masked_count_reference/result.json) · [Spelling extension](open_canvas_protocol.md) · [Answer and ballot verification](evidence/open_count_canvas_assessment/transfer.json)

| Reference loss, bits per pictured character cell including stop | Development, 1,120 cells | Test, 786 cells |
|---|---:|---:|
| Open confidence-first canvas | 3.458 | 3.844 |
| Open left-to-right canvas | 3.552 | 3.861 |
| Autoregressive count writer | 3.309 | 3.748 |

Weighting each family equally, the open adaptive writer cost 0.134 more bits per cell on development (paired 95% interval 0.049 to 0.227) and 0.056 more on test (−0.024 to 0.139). These losses assess the publisher's exact wording, including words outside the original literal and copy vocabulary. [Per-family results and reference score verification](evidence/open_count_canvas_score/result.json) · [Open writer](../models/open_count_canvas/README.md)

## Cost and deployment

Reusing the ranks of fitted word images reduced median time for 48 warm one-core requests from 0.336 to 0.123 seconds with adaptive filling and from 0.276 to 0.0715 seconds with left-to-right filling. Both implementations agreed bit for bit on 7,430,580 evaluated word probabilities and all 518 chosen positions and words. The measured speedups of 2.72× and 3.86× compare implementations of the same writer. End-to-end language quality and energy against the local 8B model remain a separate paired experiment. [Timing and parity](evidence/masked_count_index/result.json) · [Fresh CLI replay including startup](evidence/masked_count_definition_cli/README.md) · [Matched-model protocol](count_writer_matched_assessment_protocol.md)
