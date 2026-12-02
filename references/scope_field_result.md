# When the pictured request names two facts

A local expression can say “bronze inscription” whether the question requests it or asks the reader to skip it. We trained two visual readers on the same 7,918 distinct labelled instructions. Both learned each field's identity and which pictured span a question selected. The comparison reader passed the surrounding ink through four left-to-right and four right-to-left exponential summaries with decay lengths of 2, 8, 32 and 96 cells. Each model had 48,304 parameters and received 56,000 question presentations on one CPU core. The two complete fits took 60 and 74 seconds after preparation. Both used the same frozen origin and historical-clause writers. Deployment includes both writers and their physical glyph atlases.

## Can reversing the question reverse the answer?

Each cell counts distinct pairs for which both opposite questions elicited the right stopped answers on every one of 48 entries and on its substituted page. The eight pairs in each column came from four project-authored constructions and two pairs of field names. The questions are new, while the historical entries come from a previously used development partition.

| Question reader | English request, English origin | Chinese request, English origin | English request, Chinese historical forms | Chinese request, Chinese historical forms |
|---|---:|---:|---:|---:|
| Local windows | 0/8 | 0/8 | 0/8 | 2/8 |
| Persistent field | 1/8 | 1/8 | 0/8 | 5/8 |
| Previous historical writer | — | — | 0/8 | 4/8 |
| Correct cue supplied | 8/8 | 8/8 | 8/8 | 8/8 |

On the entry for 爵, the persistent reader wrote different Chinese sentences citing the oracle and bronze specimens when two Chinese requests were exchanged. With two English requests it returned the same bronze sentence both times. On the earlier direct-question development panel the new reader gave 96/576 correct English and 240/576 correct Chinese replies. The local model gave 192 and 240. Neither met the preregistered criteria. On earlier model-authored scope questions the persistent reader passed 0/6 English origin pairs and 1/12 Chinese historical pairs. The previous historical writer passed 5/12 on the latter. These small sets reuse the same questions across many pages.

## Which information is available?

In a separate 16-pair test, identical wording on either side of each field made the multiset of nine-cell windows identical after an exchange. A normalized sum of votes and weights computed only from those windows gives the same logits for both questions. The Lean proof applies to arbitrary real-valued local functions. The implementation reproduced this result within 0.000003 in the largest logit difference and returned identical choices for all 16 pairs. The measured field model gave different logits on all 16 pairs and different choices on four. It passed zero pairs. The contrast left by a scope signal after the same intervening ink is multiplied by the decay raised to the span length. Survival of a signal alone gives no guarantee that the readout uses it appropriately. When the requested span was supplied afterwards, the persistent model's expression head identified all 16 shielded Chinese mentions and 8/16 English mentions. Under its own weighting, it gave the requested expression greater mass than its competitor on only 16/32 questions.

A second author froze 30 further question pairs with a range of distances between the directional cue and two competing English-origin field names. None of the 60 questions appeared in training. The local reader chose both intended operations on 1/30 pairs, the persistent reader on 4/30 and fragment matching on 0/30. At the largest English distance, which preserves every run of up to 27 cells after the exchange, the persistent reader succeeded on one of three pairs. These are routing measurements. [Each frozen choice](evidence/scope_ladder_v1/frozen_writers.json) · [Checked distance construction and argument](../claude-codex-link/scope-ladder.md)

For the supplemental training-family example 言, three separate Chinese requests each returned the requested source specimen and stopped. A single request to explain the evolution and present all three received no answer image. The next study asks a recurrent writer to quote several changing source regions and learn when its account is complete. Exact glyph copying on an existing page and reconstructing historical evidence from memory remain different capabilities.

[Protocol](scope_field_protocol.md) · [Full scores, request-level probabilities and source families](evidence/scope_field_v1/result.json) · [Independent recount of 44,928 answer readings](evidence/scope_field_v1/audit.json) · [Lean proof](../formal/span_list/ScopedOpticalField.lean) · [Local runner and original answer images](../models/scope_field/)
