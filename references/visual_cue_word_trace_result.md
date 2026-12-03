# The free writer often wrote its predicted word, but seldom predicted a word in the attached gloss

Across 408 development usages, the model trained with genuine cues wrote its highest-scoring word in 84 answers. The model trained with exchanged cue labels wrote its own highest-scoring word in three. On the same usages there were 82 genuine-only emissions of the predicted word, one exchanged-label-only emission, two where both models emitted their respective words and 323 where neither did. The genuine model's word occurred in its attached definition just twice. [Registration](visual_cue_word_trace_protocol.md) · [Complete counts](evidence/visual_cue_word_trace/result.json)

| Top word across 408 usages | Genuine labels | Exchanged labels | Genuine model given the other usage |
| --- | ---: | ---: | ---: |
| In both the attached definition and the free reply | 1 | 0 | 1 |
| In the attached definition only | 1 | 6 | 0 |
| In the free reply only | 83 | 3 | 83 |
| In neither | 323 | 399 | 324 |
| In the other usage's attached definition | 1 | 9 | 2 |
| In both attached definitions | 0 | 1 | 0 |

For 返, the genuine model predicted *return*, wrote it, and the attached sense began “to return (to)”. For 暴力, it predicted *force*, which occurs in “violence; brutality; force”, but the free reply omitted that word. The other 406 top predictions were absent from the attached wording. Of the 84 words the genuine model emitted, 82 occurred in neither attachment. The models selected different words on the two usages of 150/204 heads under genuine training and 117/204 under exchanged training. Neither model selected words exclusive to the correct attachment on both usages of a head. [Per-usage records](evidence/visual_cue_word_trace/rows.jsonl.gz)

A match required a complete, case-sensitive sequence of native letter tiles with a witnessed end boundary. Punctuation and spaces closed a word, as did the writer's end event. No additional matching word had an uncertain boundary at the length cap. Each fit predicted a common word on ten usages, where common meant present in at least 1% of the 13,324 distinct pictured training glosses. No predicted word was on the registered function-word and generic-term list. The two genuine attachment matches occurred in 15 and 32 distinct training glosses respectively. An ordinary word can still be incidental to the headword's sense. An answer can also express the sense using a different word.

The exchanged-input column uses the other real usage at the same headword and checks its prediction against the recipient's attachment. This permutation preserves the 84 emitted-word matches while changing which attachment they are tested against. The analysis authenticated the joint freeze and attachment ledger and made no model calls. A second recount searched the source owner's candidate tile sequences and the decoded free PNGs directly for each cue with word boundaries. All 3,672 membership decisions agreed. These measurements locate lexical selection and emission errors. Complete supported definitions require the separate masked reading. [Frozen outputs](evidence/visual_cue_writer/freeze.json) · [Attachment join](evidence/visual_cue_assessment/exact.json) · [Replay code](../scripts/audit_visual_cue_words.py)
