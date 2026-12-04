# Cost and translation quality of the Egyptian glossary reader

The 4.58 MB reader can supply German dictionary entries from a pictured Egyptian line before the line reaches a large language model. In a paired comparison on 32 lines, transmitting those entries alone reduced cumulative Qwen request time from 19.660 to 13.393 seconds. The glossary alone yielded one complete development translation and zero complete test translations. Qwen given the same glossary and the original image yielded zero on either panel. One returning masked reviewer assessed both conditions against the edition. [Paired grades and original specimens](tla_cue_only_assessment_result.md) · [Reader and writer commands](../models/tla_glossary_translator/README.md)

| Measurement across the same 32 sources | Image and glossary | Glossary alone |
|---|---:|---:|
| Complete, naturally stopped translations on development | 0/16 | 1/16 |
| Complete, naturally stopped translations on test | 0/16 | 0/16 |
| Prompt tokens | 41,218 | 5,713 |
| Generated tokens | 910 | 680 |
| Prompt processing plus generation, seconds | 10.402 | 5.375 |
| Cumulative HTTP request time, seconds | 19.660 | 13.393 |
| Final GPU residency, bytes | 10,210,393,456 | 10,210,393,456 |

The CPU reader processed the original image in both conditions. Its measured cold load took 0.463 seconds and cue projection and construction of both request formats took 0.098 seconds for all 32 images. Qwen’s HTTP time was lower on 26 of the 32 glossary-only requests. Its shorter outputs contributed to the reduction. The two conditions ran in separate server lifetimes, and the pictured requests were interleaved with three other conditions that reused the same images. Both prompts referred to the picture. The sole complete gain was an offering list on development. The paired 95% interval for the development gain was 0 to 18.75 percentage points. Achievable speed at a specified whole-translation quality remains unmeasured. [Paired cost and quality ledger](evidence/tla_cue_relay_accounting/result.json) · [Service and CPU measurements](evidence/tla_glossary_relay/cost.json)

The primary experiment compared four pictured inputs. Both independently masked model reviewers credited zero complete translations from all four conditions on each split. The primary reviewer credited partial meanings on 12/32 with contextual entries, 13/32 with focal entries and 0/32 with exchanged or empty entries. The CPU retriever supplied one complete translation from its training bank. The pre-existing routing rule sent all 32 lines to Qwen, including the one the retriever answered correctly. It added 0.073 seconds of selection work after a 0.769-second retrieval-model load and avoided zero large-model calls. [Two-reviewer results](tla_glossary_assessment_result.md) · [Routing decisions, timings and paired grades](evidence/tla_glossary_routing/costs/result.json) · [Original per-source rows](evidence/tla_glossary_routing/costs/rows.jsonl.gz)

The panels were selected for a difference between the visible contextual and focal dictionary entries. This occurred on 391 of 730 eligible new lines from previously assessed components. The transmitted entries represented 173/311 word positions on the panels and every word on one line. Across all 730 lines, 55 produced an empty glossary. These coverage counts identify where discarding the image also discards distinctions among sources. [Source selection](tla_glossary_translation_data_result.md) · [Coverage and equal glossary messages](evidence/tla_cue_relay_accounting/coverage.json) · [Bounds from identical writer inputs](tla_cue_support_bound.md)
