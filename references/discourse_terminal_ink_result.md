# The final period controls termination in the pictured split writer

Separating the final punctuation mark from the last word made the frozen writer emit two nonempty groups and stop on all 48 dictionary inputs. It had exhausted its 100 decisions on every native input. The reverse edit on 32 Wikipedia inputs abolished all 32 terminations. The pixels of each glyph, including the punctuation mark, were identical in the attached and detached conditions. Only the boundary between the two final runs changed. The released writer makes its own BREAK and STOP decisions. [Prospective protocol](discourse_terminal_ink_protocol.md) · [Decoder](../ilm/visual_lm/discofuse_writer.py)

| Final mark shown to the writer | Dictionary two groups and STOP, of 48 | Wikipedia two groups and STOP, of 32 | Wikipedia exact pixels and STOP, of 32 |
|---|---:|---:|---:|
| Native | 0 | 32 | 19 |
| Add a period if missing, keep spacing | 0 | 32 | 19 |
| Attach the mark to the last word | 0 | 0 | 0 |
| Give the mark its own run | 48 | 32 | 19 |

Forty-seven dictionary inputs already ended with an attached period. One received a period in all three intervention conditions. The closing-only control shows that adding ink on that page was insufficient. All 32 native Wikipedia inputs already ended in a separate mark. An independent count of a million training originals found 999,375 ending with a standalone period and two ending with an attached period. This distribution makes learning the segmentation convention plausible. The intervention measures how the trained system behaves and does not distinguish a change in source features from a change in the available copy actions. [Training-input audit](evidence/discofuse_transfer_input/audit.json) · [All page-level transitions](evidence/discourse_terminal_ink/result.json)

The first dictionary entry in release order was *Honduras*. Its selected passage describes the Spanish word for depths and an alternative account involving a quotation attributed to Columbus. With a separate period, the writer repeats the opening in its second group and ends that group partway through the English translation of the quotation. Finishing two visible groups therefore leaves a substantive explanation error in this example. All four PNGs below are original study files. The source passage is by Wiktionary contributors, via Wiktextract and Kaikki. The example includes visual rearrangements and model-generated derivatives under CC BY-SA 4.0. [Original entry](https://en.wiktionary.org/wiki/Honduras) · [Release roster and attribution](evidence/visual_boundary_origins/sources.json) · [Licence](https://creativecommons.org/licenses/by-sa/4.0/)

| Input grouping | Pictured passage | Raw model answer |
|---|---|---|
| Native | [Input PNG](evidence/discourse_terminal_ink/first_dictionary_entry/native-source.png) | [Answer PNG](evidence/discourse_terminal_ink/first_dictionary_entry/native-answer.png) |
| Separate final period | [Input PNG](evidence/discourse_terminal_ink/first_dictionary_entry/detached-source.png) | [Answer PNG](evidence/discourse_terminal_ink/first_dictionary_entry/detached-answer.png) |

The paired checkpoint was held fixed throughout. A single CPU core evaluated 161 distinct inputs across the 320 page-condition pairs, reusing identical inputs within a page. An independent recount matched all 80 native answers to earlier pixels and reconstructed the observed group counts from blank horizontal bands in the answer images. The 48 dictionary inputs include repeated families under factual edits. The Wikipedia sample is the first 32 previously measured cases. Both panels are diagnostic. The detached condition met the registered threshold for a masked meaning assessment on new families. The first public example is descriptive and contributes no grade to that assessment. [Verification receipt](evidence/discourse_terminal_ink/verification.json) · [Measurement](../scripts/test_discourse_terminal_ink.py) · [Independent recount](../scripts/verify_discourse_terminal_ink.py)
