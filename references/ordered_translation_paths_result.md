# Where the pictured translation first differs from the English wording

The first discrepancy from the attached English wording occurred in the first four glyphs on 96 of 128 Mandarin sentences and on the first glyph for 63. At that first discrepancy on **every sentence**, the writer could draw the correct English glyph when given the code for the English image. It chose a different glyph when the code came from the Chinese image. Replaying the original preceding blocks reproduced every first discrepancy with identical continuous states. This localizes an exact-wording error. A different English wording can still translate the Chinese correctly. [Original answers and predicted states](evidence/visual_ordered_translation/freeze.json) · [Case records](evidence/ordered_translation_paths/cases.jsonl.gz)

The comparison uses the first credited English translation of each fresh source in its original release order. Each block represents four successive positions. The predictor sees the Chinese image and the preceding authentic English blocks. Once the predictor supplies a block, the English decoder scores its four positions together. The stopping decision counts as a position. Within the writer’s 192-glyph limit and final stop check, 6,860 decisions could be compared. All corresponding target shapes occurred in the English output inventory. [Registered diagnostic](ordered_visual_translation_release_protocol.md) · [Frozen runtime](../models/visual_block_translation/README.md)

| Position in the block | Decisions | Correct from English code | Correct from Chinese prediction | Certified by margin |
| --- | ---: | ---: | ---: | ---: |
| First | 1,760 | 1,758 | 735 | 7 |
| Second | 1,731 | 1,727 | 503 | 2 |
| Third | 1,703 | 1,700 | 352 | 0 |
| Fourth | 1,666 | 1,660 | 193 | 0 |
| **All** | **6,860** | **6,845** | **1,783** | **9** |

Supplying the earlier English blocks leaves the predictor correct on 41.8% of first positions and 11.6% of fourth positions. These descriptive groups include different letters and stop frequencies. A comparison that changes the decoding rule would be needed to measure how much the four-position design contributes to the decline. [Per-position arrays](evidence/ordered_translation_paths/paths.npz)

The Lean result gives a sufficient condition for preserving a correct glyph. Take the correct glyph’s lead over its nearest competitor under the English code. For each candidate, measure how much its score changes when the Chinese predictor supplies the code. If the lead exceeds the range of those score changes, the correct glyph still wins. Nine positions met that condition. All nine were correct under both codes. Zero complete sentences met it through the stop. This bound is conservative even for this checkpoint. [Lean proof](../formal/ilm_theory/IlmTheory/OrderedBlock.lean) · [Measured counts and hashes](evidence/ordered_translation_paths/result.json)

Across the full first-reference images, including the three beyond the writer’s length limit, the English codes gave 7,040 correct decisions out of 7,057, with every decision correct on 117 sentences. One of those 117 exceeded the output limit. With that limit enforced, 116 first-reference images were reproduced exactly. The separate assessment checks all 142 English alternatives and grades Chinese-input translations independently. [All-alternative assessment](evidence/visual_ordered_translation_assessment/scores.json)

For all 142 English alternatives, the 1,964 four-position blocks require 502,784 bytes when stored as 64 float32 values per block. The same images occupy 7,689,216 bytes as raw grayscale and 434,223 bytes as their actual PNGs. The credited English strings occupy 7,515 bytes in UTF-8. Thus the learned representation is 15.3 times smaller than raw grayscale and 15.8% larger than the PNGs, before model or container storage. These are storage measurements for this font and corpus. The English reconstruction has errors, and training efficiency at equal translation quality remains unmeasured. [Encoding byte counts](evidence/ordered_translation_paths/encoding_bytes.json)
