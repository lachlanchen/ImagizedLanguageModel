# The wording selects the page evidence

A user can give this 754,393-parameter system a question image and a structured entry image. A learned reader examines adjacent optical cells and selects one of four fixed pictured cues. A separate frozen 696,309-parameter writer reads the cue and page and emits English glyphs, copies earlier spellings or stops. The cue images carry no entry-specific answers. The convolutional reader learned from 2,080 English and traditional Chinese questions, in 24,000 presentations on one CPU core (20.2 seconds). Its 50,116-parameter comparator saw the same requests and used their four regional averages. Neither reader encountered a reserved question verbatim during fitting.

## Same writer and pages, different instructions

All 24 project-authored questions were frozen before fitting. Each was asked on 96 new dictionary families. Each cell gives faithful stopped replies out of 288, for three distinct questions. “Correct cue supplied” is a diagnostic requiring the intended task label.

| Reader | Question language | Full origin | Earlier spelling | Source language | Gloss | All four related pages, of 72 |
|---|---|---:|---:|---:|---:|---:|
| Direct writer | EN | 287 | 0 | 192 | 0 | 72 |
| Four regional averages | EN | 0 | 288 | 0 | 0 | 0 |
| Local convolutions | EN | 96 | 96 | 0 | 192 | 24 |
| Correct cue supplied | EN | 288 | 288 | 288 | 288 | 72 |
| Direct writer | ZH | 0 | 0 | 0 | 288 | 0 |
| Four regional averages | ZH | 192 | 192 | 96 | 96 | 48 |
| Local convolutions | ZH | 96 | 96 | 192 | 288 | 24 |
| Correct cue supplied | ZH | 288 | 288 | 288 | 288 | 72 |

The local reader selected the intended cue on 11/24 questions and the regional reader on 9/24. In both learned pipelines every properly routed request produced a credited reply on every genuine page. Wrong routes produced zero credited replies. Given the intended cue, all 144 edited question/family combinations also succeeded across the genuine page and each of its three edits. The conservative grammar accepts a neutral origin account. It checks supplied glosses, spelling, source language and stopping. It can miss legitimate paraphrases and does not require a specific inheritance or borrowing predicate. Repeated questions across pages make question count the relevant unit for wording coverage. Every autonomous candidate missed the registered criteria.

Both English questions beginning “Skip the …” name the same facts. Asked to skip the language, the local reader selected the full origin. Asked to skip the word, it selected the word. A Chinese reciprocal pair produced the same source-language selection for both. Training with separate source and request interventions makes this failure visible. The next design should distinguish requested and explicitly excluded expressions over longer distances, then test whether both answers change correctly on new, independently authored requests. The four-cue interface supports four operations. A useful book reader will need compositional instructions, ordinary pages, attested historical evidence and answers in either language.

[Predictions](optical_question_protocol.md) · [All request decisions, per-wording scores and archive hashes](evidence/optical_question_v1/result.json) · [Finished writers, printed cues and first successes and failures](../models/optical_question/) · [Claude’s conditions for a complete reply](../claude-codex-link/from-request-to-reply.md)
