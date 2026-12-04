# The correct usage rarely puts a distinctive definition word in the top eight

Across 408 pictured Chinese usages, **11** had a word unique to the attached English gloss among the genuine writer’s eight highest-scoring English cue words. Giving the writer the other Chinese usage of the same headword put such a word in reach on **16**. The full 4,500-word learned inventory contained a distinctive word for 333 usages. The writer could therefore represent a qualifying word in many cases where it failed to rank one near the top. [Native logits](evidence/visual_cue_shortlist/freeze.json) · [Results and per-usage addresses](evidence/visual_cue_shortlist/result.json)

| Cue inventory offered to a downstream writer | Genuine labels, actual usage | Genuine labels, exchanged usage | Exchanged training labels, actual usage |
|---|---:|---:|---:|
| First word | 2 | 1 | 5 |
| First eight | 11 | 16 | 17 |
| First 64 | 58 | 53 | 57 |
| All 4,500 words | 333 | 333 | 333 |

A word counted when its complete native ink appeared in the attached definition and was absent from the other definition of that headword. The same rule applied to both queries independently. At eight alternatives, none of the 204 headwords had a qualifying word for **both** usages under the genuine writer. At 64 alternatives, seven headwords did. Across the whole inventory, 141 headwords had a qualifying word on each side. An English synonym can convey a meaning without meeting this exact word criterion. [Word boundary analysis](visual_cue_word_trace_result.md)

On those 141 pairs we also measured the probability assigned to *all* eligible words. For each usage, we compared the log probability of its word set under its own Chinese input with that of the identical set under the other input, using the decoder slot’s temperature of 0.5. The genuine writer’s mean paired advantage was **0.225 nats**, with a 95% headword-bootstrap interval of **−0.003 to 0.468**. The within-head advantage was positive on 71 headwords and negative on 70. The exchanged-label writer gave 0.024 nats (−0.112 to 0.156). Every original top index, word and logit was reproduced from the CPU checkpoint before joining the development attachments. [Code at the emission freeze](https://github.com/lachlanchen/ImagizedLanguageModel/blob/3275a5a4/scripts/measure_visual_cue_shortlist.py)

Both requirements for testing an eight-branch decoder failed: at least 102 qualifying usages and a positive lower interval endpoint. The next learning question is whether broader bilingual supervision can put the requested sense within reach of the visual encoder. A separate reference-assisted experiment tests whether giving the existing decoder a correct word is sufficient to produce a useful answer. Neither calculation grades free meaning; the two masked assessments do. [Registered decision](visual_cue_shortlist_protocol.md) · [Reference-assisted intervention](visual_cue_slot_intervention_protocol.md) · [Masked free writing](visual_cue_writer_assessment_result.md)
