# Quantized Qwen on the same Chinese usage examples

An 8B Qwen vision–language model running locally recovered both dictionary attachments for **3/24 headwords** when all four inputs were images. It recovered **16/24** when given the corresponding source and candidate text in the same order. On these heads the visual writer recovered **8/24**, as did bilingual lexical alignment. Each head had two usages with different attached definitions. Every decision was made on one usage at a time. The 24 heads came from the primary study's fixed review sample. The comparison was added after the full 204-head ILM results were known. [Primary study](kaikki_example_sense_assessment_result.md) · [Comparator protocol](usage_qwen_reference_protocol.md)

| Model input and candidate order | Individual attachments, out of 48 | Both usages correct, out of 24 | First position chosen, out of 48 |
| --- | ---: | ---: | ---: |
| Qwen, original strips | 27 | 3 | 45 |
| Qwen, same strips with candidates reversed | 25 | 1 | 47 |
| Qwen, source and candidates as text | 40 | 16 | 24 |
| Qwen, same text with candidates reversed | 37 | 14 | 23 |
| ILM, original strips | 28 | 8 | — |
| Lexical alignment, original strips | 31 | 8 | — |

With the picture interface, only four Qwen decisions retained the same meaning across both candidate orders. No headword was fully correct in both orders. With the ordinary text interface, 45 decisions retained the same meaning and 14 heads were fully correct in both orders. Text was verified by rendering it back to the original picture bytes. The changed presentation includes Qwen's native text or visual processing and an instruction appropriate to that interface. Candidate position was varied within each presentation. The results show that the interface affects this benchmark. They leave general language parity and equal-quality efficiency unestablished. [Original answers and scores](evidence/usage_qwen_reference/score.json) · [Order comparison and counts](evidence/usage_qwen_order/score.json)

In a separate free response to the original headword and usage images, Qwen returned 47 natural end events and one capped response. No complete English string exactly equalled the attached gloss after surrounding whitespace was stripped. The free Qwen prose received no independent meaning grade. The ILM free-writing panel has its own masked meaning judgments. [All original Qwen strings and stop events](evidence/usage_qwen_reference/outputs.json) · [Masked ILM readings](evidence/visual_usage_assessment/review/summary.json)

All measurements used local Qwen3-VL-8B-Instruct Q4_K_M, manifest `0533d74300e4f9bc367d675d4e64ffd073d50ff16a2b4096cc2e8a1cf8c96319`, through a dedicated Ollama instance on one RTX 4090 D. Selection used a constrained A/B JSON response with greedy decoding. The standard order and all reversed/text responses were frozen to separate files before joining their corresponding answers. The initial four-picture request exceeded a 4,096-token server slot; after preserving that attempt, all 96 original requests ran with a 32,768-token slot, including a fresh first free reply. The later 144 order and presentation diagnostic calls used the same larger slot. These local inference runs do not measure Qwen's pretraining cost or establish that its training data excluded these dictionary entries. [Input bindings](evidence/usage_qwen_reference/plan.json) · [Preserved initial attempt](evidence/usage_qwen_reference/context_4096/README.md) · [Diagnostic outputs](evidence/usage_qwen_order/outputs.json)
