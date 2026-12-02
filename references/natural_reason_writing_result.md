# Writing and quoting natural English origin explanations

Two visual systems answered the same pictured question about an English dictionary entry. One composed successive word images. The other learned where a supporting passage began and ended. On the second panel of 24 unseen development families, 24 contextual quotations communicated the reason, as did 24 complete source paragraphs. The free writer gave zero complete answers. For *vinyl*, the passage reader selected 14 of 44 word images, connecting Latin *vīnum* with ethyl alcohol in wine. The public image-only command produced the same PNG byte for byte. [Runnable reader](../models/visual_reason_passage/) · [Actual answer](../models/visual_reason_passage/examples/vinyl/contextual.png)

## Free composition

We fitted a 471,747-parameter optical pointer-generator on 662 of the 663 natural training entries. One published historical premise was quarantined before fitting. The common network received 500 updates. Its successors each received 150 matched updates on the same draws from 31 reviewed pages. One learned to reproduce the source reason and the other learned the independently worded explanation. Inference took the pictured page and question as input. Each step could emit a stored image, copy one at any visible position, or stop. Source and question layout used aligned 32-pixel glyph cells. Text supplied the supervision and typesetting during preparation. The natural paragraphs and the 31 editorial answers were typeset in this aligned layout for this trial. The earlier proportional Pango pages remain a separate rendering. No text teacher was used at inference.

| First 24 development families | Complete | Supported fragment | Other | Stopped |
|---|---:|---:|---:|---:|
| Common writer | 0 | 8 | 16 | 21 |
| Adapted to source reasons | 0 | 5 | 19 | 24 |
| Adapted to editorial prose | 0 | 0 | 24 | 23 |
| Supplied exact reason fragment | 5 | 19 | 0 | 24 |

On *bleacher* the common writer reproduced the start of the explanation before substituting “the addicts” for the sun. In 19 of 24 cases the final word image of the silver reference was absent from both the 3,135-image output atlas and the input. Source punctuation frequently attached to the last word while the target omitted it. Those exact reference bitmaps had zero support under any setting of this writer's scores. Other faithful phrasings remain possible. Semantic credit was independent of exact reference matching. [Training and original output archive](../publication/ilm-nature/evidence/natural_reason_writer_v1_outputs.zip) · [Frozen assessment](evidence/natural_reason_writer_v1/blind_readings.json) · [Counts and support audit](evidence/natural_reason_writer_v1/result.json)

## Keeping the supporting passage together

Both passage models fitted start and end scores on 18,628 pictured word positions across the same 662 entries. One learned the shortest whole-word interval covering the cause. The other learned the sentence containing it, including its attribution. With left and right scores added, the best start up to each end suffices to find the best interval in a single scan. A separate enumeration of all 13,197 possible intervals per arm on the second panel recovered every selected pair and every original output word image. The two fits together took 3.6 seconds on this workstation. The recurrent training and the two passage fits ran on CPU alongside the registered GPU experiment. Initial font preparation failed on a bitmap font before optimization and succeeded with scalable outline fallback. [Lean argument](../formal/span_list/NaturalPassage.lean) · [Exact interval replay](evidence/visual_reason_passage_v1/interval_audit.json) · [Training receipt](evidence/visual_reason_passage_v1/fit.json)

| Next 24 development families | Complete | Supported fragment | Other |
|---|---:|---:|---:|
| Free editorial writer | 0 | 0 | 24 |
| Learned short passage | 5 | 18 | 1 |
| Learned contextual passage | 24 | 0 | 0 |
| Supplied reason fragment | 5 | 18 | 1 |
| Rule-selected sentence | 22 | 1 | 1 |
| Entire paragraph | 24 | 0 | 0 |

The contextual reader gained 19 complete explanations over the matched short-passage reader. The paired 95% percentile interval was +62.5 to +95.8 percentage points. It reproduced the rule-selected sentence exactly in 17/24 cases. For *beway*, the rule selected a German comparison containing the word “because” inside a gloss. The contextual model returned the full paragraph, including the derivation from *by way*. Across the panel it returned the whole paragraph 13 times, including all ten single-sentence entries. On 14 multi-sentence pages it retained a median 81.8% of the words, missing the 80% compression threshold. Its factual criterion passed. A whole-paragraph copy scored equally well. [Registered thresholds](visual_reason_passage_protocol.md) · [Complete counts](evidence/visual_reason_passage_v1/result.json) · [Original source and answer images](../publication/ilm-nature/evidence/visual_reason_passage_v1_outputs.zip)

The two panels contained different development families selected in fixed hash order. The official test portion remains reserved. A single Codex reviewer read the original sources and exact text obtained by matching every output word image. Every match was unambiguous. Per-family answer order was shuffled by digest and duplicate outputs were assessed once. Arm labels were hidden, though style and verbatim passages can reveal the method. The ratings measure agreement with the supplied dictionary. They do not establish independent historical truth. Both methods were tested with one fixed question, on short entries selected to contain an explicit reason marker. The next scientific question is whether freely written answers can preserve such a passage's proposition and qualification on a new source. [Dataset and attribution](../datasets/ilm_etym/origin_reasons/)

A separately registered support calculation allowed one terminal cell to be removed from a visible word. This made all 19 missing terminal reference images available on the first panel, and all 256 reference positions became reachable by copying alone. On the 31 editorial training pages the number of individually copyable target positions rose only from 247 to 265 of 518. All 518 editorial positions were already present in the trained atlas. This difference motivates measuring an actual crop-enabled writer separately from geometric reachability. [Per-page image hashes and counts](evidence/natural_reason_writer_v1/suffix_support.json)
