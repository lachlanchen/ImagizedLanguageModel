# The span writer supplied ten required edits and lost 23 accepted copies

The visual span writer matched a complete human revision on **82 of 256** fresh development pages. The prior shortest-gap writer matched 96, copying matched 95, and running the span writer with another article’s context matched 48. On the 159 pages where every feasible human reference changed the selected sentence, the span writer recovered ten exact revisions and the prior writer recovered one. On 23 other pages it changed an accepted original into a wording outside the recorded references. The net changes were −14 against the prior writer, −13 against copy and +34 against exchanged context. Only the exchanged-context advantage met its registered threshold. The result does not qualify a new masked semantic assessment. [Registration](visual_context_span_writer_protocol.md) · [Frozen per-page scores, votes and transitions](evidence/context_span_writer/score.json)

| Condition | Exact on all 256 | Exact on 159 requiring an edit | Changed from copy on all 256 | Feasible annotation votes matched, out of 1,134 |
|---|---:|---:|---:|---:|
| Span writer, original context | 82 | 10 | 107 | 257 |
| Prior shortest-gap writer | 96 | 1 | 3 | 289 |
| Identity copy | 95 | 0 | 0 | 287 |
| Span writer, exchanged context | 48 | 0 | 129 | 149 |

| Comparator | Both exact | Span writer alone | Comparator alone | Neither exact |
|---|---:|---:|---:|---:|
| Prior shortest-gap writer | 73 | 9 | 23 | 151 |
| Identity copy | 72 | 10 | 23 | 151 |
| Exchanged context | 39 | 43 | 9 | 165 |

Of the 95 pages accepting identity, the span writer copied 70 exactly, supplied a different accepted wording on two, and lost exact agreement on 23. On the 159 pages requiring a change, its paired gains and losses were 9 and 0 against the prior writer and 10 and 0 against each other control. On two pages all judgments were impossible, so no arm could earn exact credit. All sources and all feasible target strings rendered. The 1,300 original annotations comprised 847 revisions, 287 unchanged votes and 166 impossible votes. Each page scored once if any feasible target matched its complete sequence of pictured words. An unmatched wording can still be a faithful revision. [Per-target results and all original vote categories](evidence/context_span_writer/score.json)

All 256 case IDs were new to this evaluation block. They span 251 source components and 251 distinct normalized article titles. Fourteen pages came from 14 components already represented at development positions 0–255. The ten exact revisions on change-required pages came from ten components, nine new to the development evaluations. The 23 losses against copying came from 23 components, 22 new. The admitted training manifest shared zero source components and zero normalized article titles with this block. [Development manifest](evidence/decontext_data/dev.manifest.jsonl.gz) · [Training manifest](evidence/decontext_data/train.manifest.jsonl.gz) · [Sealed case IDs and paired results](evidence/context_span_writer/score.json)

## Which edits could the writer express?

For each reference, the full-motor check tests whether one contiguous replacement could reproduce its entire word-image sequence. The inserted material must occur in a single pictured region. Insertion at a boundary, deletion and retaining the sentence are also legal. A second check asks whether any matching surface occurred among the frozen proposals actually scored by the writer. On the 159 pages requiring an edit, **73** had an exact answer available to the motor, **40** had one on the shortlist and **10** had one selected. Across the entire panel those counts were 168, 135 and 82. [Per-reference edit witnesses and shortlist membership](evidence/context_span_writer/score.json)

| Disjoint outcome | All 256 | Edit required, 159 |
|---|---:|---:|
| No feasible human reference | 2 | 0 |
| No feasible reference expressible by one legal edit | 86 | 86 |
| Expressible reference, all matching surfaces absent from shortlist | 33 | 33 |
| Matching surface shortlisted, another surface selected | 53 | 30 |
| Matching surface selected | 82 | 10 |

## First gain and first loss

The first gain against each control came at manifest position **264**, counting from zero. The writer expanded “Aalto” to “Saara Aalto” in a sentence about the singer’s appearance on *The X Factor UK*. One of the five human revisions matched the complete output. Copying and the prior writer retained “Aalto”. With exchanged context, the writer inserted “Normandy landings” in the singer’s place. [Original gain source](../models/context_span_writer/examples/gain/source.png) · [Original span-writer output](../models/context_span_writer/examples/gain/trained.png) · [Source article revision](https://en.wikipedia.org/w/index.php?oldid=846611261)

The first loss against each control came at position **262**. The passage says that detectors can measure particle energy and other attributes. The writer replaced the generic plural “Detectors” with “Particle detector”. One annotator accepted the original and four supplied revisions. None matched the writer’s output. All three controls retained the original. The ZIP contains the source, donor page, original neural, identity and exchanged outputs, and a separately rendered matching human reference for each example. On both pages, the prior writer’s original PNG is byte-identical to the archived identity PNG. [Original loss source](../models/context_span_writer/examples/loss/source.png) · [Original span-writer output](../models/context_span_writer/examples/loss/trained.png) · [All specimen PNGs](evidence/context_span_writer/specimens.zip) · [Source article revision](https://en.wikipedia.org/w/index.php?oldid=830570306)

## Training and verification

The training bank contained 287 individually accepted pairs. The copy motor could express 277 targets, comprising 187 changed revisions and all 90 unchanged answers. Ten changed targets had no legal path. The writer trained 10,173 parameters for 12 passes over the reachable cases, with 3,324 updates and a frozen optical feature extractor. The recorded fit took 15.48 seconds on one CPU core. Development generation and replay took 22.32 seconds, with a recorded peak of 1,090,372 KiB. Output ends mechanically after one edit or a keep action. The training bank favors literal source-supported revisions, and each training candidate received one model-based review. [Training receipt](../models/context_span_writer/fit.json) · [Training population and review limitations](verified_decontext_training_result.md) · [PNG inference and weights](../models/context_span_writer/README.md)

Scoring used development manifest positions 256–511 after both writers’ emissions were frozen. The scorer verified the source order, the actual exchanged page and its donor, and the original word-image sequence of every output. A separate enumeration of compatible left and right boundaries agreed with every motor-reachability judgment for all 873 distinct within-page target strings. The sample images reproduce the frozen bytes; the human reference images are later renderings of the chosen annotations. The official test split remained reserved. The source material is from English Wikipedia and the human revisions are from Choi et al.’s Decontextualization release, distributed under CC BY-SA 3.0. [Independent scorer](../scripts/score_decontext_span_writer.py) · [Frozen score and image hashes](evidence/context_span_writer/score.json) · [Data provenance and licence](decontext_source_qualification_result.md)
