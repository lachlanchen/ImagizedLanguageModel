# Writing a word origin from two independently changing facts

Given the pictured rows for *infundibulo-*, the repeated-read model wrote **From Latin infundibulum.** This was the first exact answer in the preselected order. On the first evaluated word, *shaken*, the source-language and earlier-form rows held *Japanese* and 車剣. Its reply included both, then added the unsupported reading *Shinghu*. A one-row model returned only *Japanese* on that same page. Both results are autonomous CPU outputs. [Correct answer pixels](../models/pictured_origin_prose/examples/first-exact/actual.png) · [First answer pixels](../models/pictured_origin_prose/examples/first/actual.png) · [Run either writer](../models/pictured_origin_prose/README.md)

## Matched experiment

We joined the English Wiktionary prose and ancestry records by headword and etymology number. The opening sentence or line had to contain one whole occurrence each of a distinct immediate term and its source language, fit within 112 printed cells and use supported glyphs. Heads with multiple eligible senses were excluded. The training split contains 28,469 entries from 25,909 connected families, yielding 28,153 distinct original sentences. A further 3,266 entries form the held pool. Neither an identical head/donor identity nor an identical target sentence crosses the split. Distant kinship and common phrasing can still overlap. The printed questions were constructed. The combined-answer targets came directly from the etymological prose. A combined response often had additional details that the displayed fields could not determine. [Source data and licences](../datasets/ilm_etym/README.md) · [Split hashes](evidence/pictured_origin_prose_v1/data.json) · [Registered comparison](pictured_origin_prose_protocol.md)

Each writer has 696,309 parameters initialized from scratch and a fixed bank of 2,611 physical training glyphs. It consumes four ordered spatial summaries of ink density per strip. The page supplies an earlier form, language, relation and optional gloss as pictured key–value rows. The layout includes a heading. This model receives the rows and question only. A GRU can print a literal image, copy a whole row value or stop. The one-row writer commits to one address before decoding. The repeated-read writer can attend to all visible rows and choose an address every time it writes. Both had the same initialization, training questions, pages, target images and update budget. In the single-row fit, other target values had to be generated literally. Both fits used supervised first-copy locations during training and autonomous selection at inference. No text teacher, OCR engine, external weights or spell-checker participates in inference. The question wording supplies a task cue and the learned writing repertoire is finite. Copied data can contain any shape.

We froze 240 distinct held families before fitting. Each provides a genuine entry and three constructed variants in a two-by-two swap of donor term and language. The substitutions test grounding and need not describe a historically attested alternate origin. The reference for an altered page substitutes those strings into the original sentence. Each page has three separately pictured questions. The evaluation script saved 5,760 actual outputs. An independent audit reloaded the pixels and reproduced all exact and two-value counts. [Panel](evidence/pictured_origin_prose_v1/panel.json) · [All counts, example transcripts and archive hashes](evidence/pictured_origin_prose_v1/score.json) · [Physical recount](evidence/pictured_origin_prose_v1/raw_audit.json)

| Free answer measure | One row | Repeated access |
|---|---:|---:|
| Both complete values and stop, four pages per family | 0/240 | 237/240 |
| Entire reference and stop, four pages per family | 0/240 | 12/240 |
| Both complete values and stop, individual pages | 0/960 | 956/960 |
| Entire original sentence and stop, genuine pages | 0/240 | 17/240 |
| Exact short reply to reworded term request | 0/960 | 0/960 |
| Exact short reply to reworded language request | 0/960 | 2/960 |

The continuous value strips appeared in source order on all 956 stopped combined replies containing both. The remaining four also contained both values and reached the decoding limit. Every family responded to either source edit. The registered comparative criterion returned true. Its short-answer retention threshold was 90% of a zero-scoring control, which supplies no useful minimum. The 2/1,920 absolute single-field result fails a practical instruction-following test. With two familiar training wordings on the very same 240 original pages the repeated model returned 240 exact terms and 240 exact languages. The earlier 442k writer, evaluated with the newly phrased requests, included the requested value alone on 240/240 term and 232/240 language cases, in its learned sentence format. It included both facts on zero original pages given the combined prompt. Keep that earlier writer as the single-fact baseline.

## Source assessment of the first twelve genuine combined replies

This was a descriptive comparison by the project agent using the pictured fields and source text, without an independent blinded human review. The first twelve original pages were fixed by hash order. The criterion here is an added claim with no support in the displayed fields or attested sentence. Omissions and excessive certainty can also make a reply inadequate.

| Assessment | Headwords | Source comparison |
|---|---|---|
| Unsupported readings | shaken, Yichang, Matsuno | Each ends in *Shinghu*. The texts instead give *shaken*, *Yíchāng* and *Matsuno*. |
| Unsupported gloss or lexical addition | cue, loco moco, Briody, Croney | The outputs introduce *hord*, *to stree*, *dender*, and *to sear* with an extra suffix. |
| Unsupported decomposition | childbearing, householder | Both outputs give *rever + -er*. The second source gives *household + -er*. |
| No detected new unsupported detail | bidgee-widgee, trilobite, Aguiniga | The two requested fields appear. The first omits the intervening New Zealand English form. The last omits a recorded variant. |

Nine of twelve have unsupported additions. An input-identifiability audit found 727 groups of training records with identical available field values and different original sentences. With canonical key order and a fixed request, even choosing the most frequent sentence within each group incurs at least 1,090 exact misses over the 28,469 training entries. This finite-data bound concerns reproduction of original wording. It neither requires reproducing unprovided facts nor measures the rate of fabricated content. [Audit](evidence/pictured_origin_prose_v1/identical_evidence.json)

## Cost and next change

Each fit used 1,600 updates and 102,400 presentations on one RTX 4090 D. The optimized loops took 12.7 and 12.6 seconds, with peak allocated PyTorch memory below 412 MiB in both. These times exclude corpus joining, rendering, feature caching, evaluation and software overheads. There is no matched-quality efficiency estimate against a conventional LLM. The existing Lean one-row bound predicted a restriction on expressibility. The paired image experiment measures whether using additional evidence helped. Claude's audited attention results bound concentration under score margins; they give no guarantee of truthful prose. [Fit receipts](evidence/pictured_origin_prose_v1/repeated.json) · [One-row bound](../formal/span_list/OneRowReply.lean) · [Attention derivation](../formal/ilm_theory/IlmTheory/Attention.lean)

Separate the two observed failures in follow-up fits. Preserve all controls. The first change should compare the same evidence and writer with attested clauses supported by the displayed fields versus original sentences with unprovided details. Test unfamiliar prompts, both source edits and unsupported additions, including whether a missing gloss changes the reply. Independently train a pictured request to specify which facts belong in the reply and apply an absolute short-answer criterion. Keep all previous held questions as development material and reserve new wording for a separate author.
