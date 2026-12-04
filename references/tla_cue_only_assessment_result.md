# One complete offering list from the contextual glossary alone

On the same 32 Egyptian passages, the Qwen writer given only the contextual German glossary earned **one complete, naturally stopped translation**. The same writer given both the glossary and the hieroglyph image earned zero on the same masked reading. The gain occurred on DEV. On TEST, neither condition earned a complete translation. The optical word reader consumed the original Egyptian image in both conditions. [Pre-output assessment protocol](tla_cue_only_assessment_protocol.md) · [Paired scores](evidence/tla_cue_only_assessment/result.json)

| Outcome | DEV, 16 components | TEST, 16 components |
|---|---:|---:|
| Stopped whole, glossary alone / image and glossary | 1 / 0 | 0 / 0 |
| Partial only, glossary alone / image and glossary | 5 / 5 | 5 / 6 |
| Glossary-only gains / losses on whole meaning | 1 / 0 | 0 / 0 |
| Whole difference in percentage points, paired 95% interval | +6.25 [0, 18.75] | 0 [0, 0] |
| Natural endings, glossary alone / image and glossary | 16 / 16 | 15 / 15 |

The pooled difference was one source out of 32, or +3.125 percentage points. Neither condition received both-correct credit on any source. The calls produced different visible German answers on all 32 sources. Each condition had one capped answer and no failed requests. The reader flagged one uncertain glossary-only answer on TEST and one uncertain image-plus-glossary answer on DEV. All cards received a fidelity grade. [Individual votes and stops](evidence/tla_cue_only_assessment/judgments.jsonl.gz)

The gain was Earlier Egyptian row 1715. Its offering list asks for a thousand each of bread, beer, cattle, greylag geese, alabaster and clothing, and five thousand fowl. The image-plus-glossary reply named an alabaster vessel without its quantity. The glossary-only reply supplied the missing thousand and, like its counterpart, expressed the final quantity as five repetitions of a thousand birds. The reader credited that complete enumeration. There were no losses in the reverse direction. Original source and answer PNGs are preserved as `dev/first_gain/source.png`, `full.png` and `relay.png`. [Specimen PNGs](evidence/tla_cue_only_assessment/specimens.zip) · [Both replies, edition wording and reasons](evidence/tla_cue_only_assessment/specimens.json)

The supplemental reading used a separate shuffle and a single model reviewer after that reader's primary ballot was sealed. On the 32 re-presented image-plus-glossary replies, stopped-whole judgments agreed on 32/32 and full fidelity categories on 31/32. One DEV reply previously rated partial was rated none on the second reading. The reviewer disclosed prior exposure to these sources and possible recognition of repeated wording. Every German reference came from the original edition, and the reviewer had no independent Egyptological credential. [Supplemental ballot](evidence/tla_cue_only_assessment/ballot.json) · [Primary assessment](tla_glossary_assessment_result.md)

Each supplemental request was independently checked against its original image-plus-glossary request. Removing the Qwen image attachment preserved the complete ordered lexical evidence, text of the instructions, decoding parameters and source address. The same hardware, writer and optical front end were used. The production receipt records 5,713 prompt tokens for the 32 glossary-only calls and 41,218 for their image-plus-glossary counterparts. The observed complete-meaning counts are too sparse to establish equal translation quality. The comparison had no prespecified equivalence margin. [Release and raw requests](evidence/tla_glossary_relay/freeze.json) · [Measured execution cost](evidence/tla_glossary_relay/cost.json)
