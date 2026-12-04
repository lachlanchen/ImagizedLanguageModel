# Reading the meaning of a printed seal character

On 48 original seal-script headwords, two masked readers credited the learned visual dictionary with 29 complete meanings and Qwen3-VL 8B with two. Both selected the same whole answers under independent review. Every credited visual-dictionary answer retrieved the correct headword from a separately labelled reference gallery. Where the target head was missing from that gallery, the reader recovered zero of 15 meanings. The experiment measures access to Xu Shen’s dictionary from an unfamiliar printed form. [Matched cases and gallery coverage](evidence/seal_meaning_cost/result.json) · [Original ballots and confidence intervals](seal_gloss_meaning_assessment_result.md)

| Whole meanings, both reviewers | Development, 24 families | Test, 24 families |
|---|---:|---:|
| Learned visual dictionary, full gallery | 16 | 13 |
| Fixed optical features, full gallery | 6 | 5 |
| Learned visual dictionary, training heads only | 0 | 0 |
| Qwen3-VL 8B, original crop alone | 0 | 2 |

The full gallery contained the correct catalogue head on 18 development and 15 test requests. The learned reader retrieved it on 16 and 13, respectively. The training-only gallery contained none of the 48 heads. Qwen received a crop and an instruction asking for the original opening. The visual dictionary had both reference exemplars and their entries. That difference in available evidence matters when interpreting both accuracy and elapsed time. On the same requests, the paired difference in whole credit between the learned open dictionary and Qwen was 16/24 on development (95% interval 45.8 to 83.3 percentage points) and 11/24 on test (25.0 to 66.7). [Original reader, data and training](seal_gloss_reader_result.md) · [Mapping and paired clocks](evidence/seal_meaning_cost/cases.jsonl.gz)

## What a literal comparison missed

For 親, the printed opening is 至也. Qwen returned 親，至也. For 禠, the recorded opening is 福也 and Qwen wrote 福，佑也. Both reviewers credited these two replies for the meaning. They also credited the fixed optical reader’s 吉也 for the recorded 祥也 under 禎. These three changes account for the difference from the original string scores. Across the 156 distinct source–answer cards, the readers agreed on all whole-credit decisions and on 155 three-category judgments. Both were model readers with access to the full Xu entry while grading. Familiarity with the edition through pretraining is unknown. [Assessment design](seal_gloss_meaning_assessment_protocol.md) · [Per-response readings](evidence/seal_gloss_meaning_assessment/judgments.jsonl.gz)

The first native-only whole answer was 曰, with the printed opening 詞也. The first newly credited Qwen answer was 親. A separate check located both actual headwords and their adjacent openings in the original Kyoto page images and matched the original JPEGs of all 48 requests. [Original page addresses and credited excerpts](evidence/seal_gloss_meaning_source/README.md)

## One-core dictionary lookup

The specialized reader returns the selected head, its short definition, the full Xu text, entry ID, exemplar address and exemplar head. It skips the eight additional experimental answers computed by the original reader. A binary32 gallery comparison with a conservative numerical error bound certified the winner for 1,384 of the 1,386 held crops. The other two used the original binary64 comparison. All six fields matched the frozen original on every crop. The certificate concerns the selected address under the specified CPU arithmetic. A wrong dictionary match can also have a certified winning address. [Bound and FIT replay](seal_lexical_lookup.md) · [All held results](evidence/seal_lexical_serving/result.json)

Six alternating one-core passes took a median 0.181 seconds for the 48 images, compared with 0.595 seconds for the original nine-answer code. A fresh process took 1.235 seconds through its first answer and used 626 MiB peak RSS. For the 47 requests after the first, the warm CPU calls took 0.178 seconds; the archived local 8B HTTP calls took 31.722 seconds, a 178-fold elapsed-time ratio across the two serving setups. The CPU timings include image decoding and reference lookup. The original 8B timings include the HTTP service and generation. The native reader used a trained 114,664-parameter encoder and 13,371 gallery exemplars. Comparable pretraining cost and energy for the two systems remain unmeasured. [Timing design](seal_lexical_serving_protocol.md) · [Source and apparatus audit](evidence/seal_gloss_meaning_source/result.json) · [Fitted reader](../models/seal_gloss_reader/fit.json)

### A smaller installation

A NumPy implementation reads the original encoder weights and gallery and runs the convolutions and normalization on CPU. In a fresh Python process it returned all 48 readings in 0.539 seconds, using 71.9 MiB peak RSS. The PyTorch batch reader took 1.567 seconds and 625.4 MiB in that comparison. With the models already loaded, the NumPy reader's dense search took 0.241 seconds per 48 images, compared with 0.174 seconds for the PyTorch reader with bounded search. All six returned fields matched on all 1,386 original held crops. The encoder implementations differed by up to 1.34 × 10⁻⁷ in a descriptor coordinate on 32 training images, so agreement across implementations on new images requires empirical verification. [Deployment and parity measurements](evidence/seal_numpy_serving/result.json) · [Batch command](../scripts/read_seal_batch.py)
