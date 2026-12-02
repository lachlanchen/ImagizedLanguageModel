# A pictured instruction can be calibrated by the answer it elicits

A small visual writer can compose a caption using the actual oracle, bronze and small-seal strokes on a supplied entry. A previous writer repeated the bronze image under a missing small-seal label on 22 English deletion failures. We changed the training mixture, tested whether the writer needed an explicit representation of the visible rows, and measured how strongly its answers depended on the particular question image used to invoke an operation. [Preceding result](sourced_history_result.md)

## Training and controls

Both recurrent writers started from the same initialization and received 3,200 batches of 32 on 4,252 local catalogue entries from 4,047 families. The seven nonempty combinations of three historical stages were balanced in expectation. A source page could include a pictured gloss, and a pictured replacement could change a specimen. Each step selected a caption glyph, a source row or a stop. The inventory writer added a learned projection of the sum of the visible key images' features to its persistent question state. The matched writer multiplied that projection by zero. The checkpoints each store 226,612 parameters. One CPU thread trained them in 162 and 164 seconds respectively. Those times exclude data preparation, calibration and evaluation. [Protocol](page_inventory_protocol.md) · [Fit and source hashes](evidence/page_inventory_v1/fit.json)

The original development reservation yielded just three fresh complete families. We registered a replication with 32 complete and 32 partial families before scoring the new weights. Under the original direct wording, English six-page scores were 0/64 for the prior writer, 0/64 after forbidding repeat row selection, 0/64 for the matched writer and 1/64 for the inventory writer. The inventory writer scored 2/64 in Chinese. The projected row-label subsets had minimum pairwise distance 4.115. With additive error smaller than half that distance, a nearest-subset decoder would distinguish them. Representation alone did little to improve the answers to those questions. [Replication protocol](page_inventory_replication_protocol.md) · [Trials](evidence/page_inventory_v1/replication.json) · [Recount and measured margins](evidence/page_inventory_v1/audit.json) · [Lean proof](../formal/span_list/VisualInventory.lean)

## Holding the weights fixed

A fragment reader compares the question image with 326 training questions divided into six operations per language. These request a full account, a chronological list without the gloss, a reversed list, or one of the three individual forms. Qwen3:8B authored two additional questions per operation per language from task descriptions. It provided no answers and takes no part in inference. On these wordings the reader identified 11/12 English and 8/12 Chinese operations. When the writer received the first familiar cue in the intended group, it passed all six page versions in English on 2/64 trials and in Chinese on 64/64. The same scores held for both new weights. [External wordings](evidence/page_inventory_v1/second_author.json) · [Request intervention](history_request_routing_protocol.md) · [62,664 audited readings](evidence/page_inventory_v1/routing_audit.json)

We then ran every familiar cue on eight complete training families under all seven stage masks. For each writer and operation we selected the cue maximizing its weakest mask score, then its overall score. Ties used original cue order. The selected cue indices, question bank and weights were frozen before the confirmation sweep. Replication English six-page cases rose to 64/64 for the inventory writer and 62/64 for the matched control. Both retained 64/64 in Chinese. [Selection protocol](history_cue_calibration_protocol.md) · [Training-page measurements](evidence/page_inventory_v1/calibration.json)

## Confirmation on 32 further families

Sixteen entries had three stages and sixteen had partial evidence. Each complete entry was tested with its original page, each of three rows removed, two stage labels exchanged while leaving the specimens in place, and one stage supplied with a different specimen. A six-page trial earns credit only for six exact output images with six model stops. The two questions per operation recur across families. These families are fresh for this comparison. The question wordings had already been used on the replication set.

| Inventory writer on confirmation | English | Chinese |
|---|---:|---:|
| All six full accounts, direct question | 0/32 | 16/32 |
| All six, first familiar cue after routing | 0/32 | 32/32 |
| All six, calibrated cue after routing | 32/32 | 32/32 |
| Full account, original page, calibrated | 64/64 | 64/64 |
| Present single stage, calibrated | 326/326 | 326/326 |
| Absent single stage, calibrated | 154/154 | 154/154 |
| List without gloss, original page, calibrated | 45/64 | 2/64 |
| Reverse list, original page, calibrated | 64/64 | 26/64 |

The calibrated matched control also passed all 32 six-page trials in each language. On all original pages it gave 52/64 English full accounts, below the registered 90% threshold, and 64/64 Chinese. The inventory writer passed all registered full-account and single-stage thresholds. Both models had the same list and reversal scores. Supplying the intended group to the calibrated inventory writer raised both Chinese list scores to 64/64. Exactness was recounted directly from every archived source and output image, with stops taken from the original decoder receipts. [39,936 evaluations](evidence/page_inventory_v1/calibrated_results.json) · [Independent pixel recount](evidence/page_inventory_v1/calibrated_audit.json)

On the first complete confirmation entry, 犹, the first familiar cue reproduced both surviving forms after small seal was removed, then stopped too early. The calibrated cue preserved both forms and added the entry's gloss, “Meaning a large ape.” On 靳 the Chinese request explicitly excluded an explanation and the writer still included it. Both cases can be replayed from their original page and question PNGs. [Successful reply](../models/page_inventory/examples/confirmed-absence/answer.png) · [Scope failure](../models/page_inventory/examples/confirmed-scope-error/answer.png) · [Run the model](../models/page_inventory/)

The measured capability is quotation and assembly from a labelled, aligned page. Absence means missing from the supplied page. The gloss is copied in its original language. Each arm used one random seed. New independent wording, natural page layouts, causal historical explanation, open translation and computation at matched answer quality each need their own evidence.
