# A visible address makes unfamiliar ink writable

A pointer to the pictured lemma enabled the writer to emit **46 distinct glyph images absent from its training answers**. It emitted such ink in 45 of 1,157 replies. For the pictured clause 从艸。隺聲。 in the entry for 蒮, the first reply containing an unfamiliar glyph was 。隺聲。 The second glyph came from the source. This four-glyph answer terminated normally. All four policies matched zero complete authentic notes on the 999 referenced clauses. [Original source and reply PNGs](evidence/duan_visible_glyph/specimens.zip) · [Ordered readbacks](evidence/duan_visible_glyph/verification.json)

| Writer | Bits per reference event | Bits/event, equal headword weight | Replies ending by EOS | Different reply images |
| --- | ---: | ---: | ---: | ---: |
| Corpus counts | 48.837 | 54.154 | 1,157 | 1 |
| Adaptive source model without copying | 48.819 | 54.114 | 1,138 | 391 |
| Adaptive source model with copying | **43.569** | **48.005** | 842 | 634 |
| Same model with the exchanged lemma | 47.721 | 53.292 | 842 | 634 |

The source reduced prediction cost against all three registered controls. Across 41,959 reference events, 109 were unfamiliar forms present in the original lemma. Those events averaged 239.89 bits with the pointer and 2,210.45 without it. These 109 positions accounted for 214,792 of the 220,267 bits saved against the adaptive model without copying (97.51%). The 633 remaining unfamiliar events cost 2,342.80 and 2,342.65 bits, respectively. Generation used only the pictured input and each model’s previously chosen glyphs. Scores use the previously assessed 1,000 notes across 409 headwords. [Protocol](duan_visible_glyph_protocol.md) · [Complete scores](evidence/duan_visible_glyph/score.json)

The pointer also amplified copying. Of 1,157 replies, 95 reproduced the lemma exactly, 472 used only glyphs found in the lemma, and 315 reached the 256-glyph limit. Without the pointer, 19 reached the limit. In the first changed reply, the model repeated 。付聲 until cutoff. Among the 41 referenced replies that contained unfamiliar source ink, 18 used at least one such glyph occurring somewhere in an authentic note. No new semantic judgments were made. A source pointer solves a representation problem while leaving the choice and duration of copied material open. [All emitted PNGs](evidence/duan_visible_glyph/pixels.zip) · [Per-note likelihoods](evidence/duan_visible_glyph/notes.jsonl.gz)

The model updates the mixture weight after each event. One branch uses corpus counts. The second mixes lemma-conditioned counts with a distribution over visible source positions. The posterior is reset at every new note. Eventwise probabilities and the complete-note mixture agreed for every reference. All original corpus-only greedy answers and stops matched the earlier release. The native PNG interface uses the previously fitted language checkpoint and spatial ink table. [Python interface](../scripts/write_duan_visible.py) · [Model implementation](../ilm/visual_lm/duan_visible_copy.py)
