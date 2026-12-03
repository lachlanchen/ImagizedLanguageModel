# The prediction gap within the same held-out passages

On the 38 eligible held-out test passages, the ordinary setting-B network's advantage over the frozen 2²⁴-cell counting learner rose from **1.719 to 2.548 bits per token**. The mean within-passage increase was **0.829 bits per token** (95% interval 0.261–1.320). The increase occurred on 31 of the 38 passages. Scoring the earlier and later positions of the same passages removes the change in passage membership between the two bins of the original analysis. [Original held-out table](held_position_gap_setting_b.md) · [Per-passage values](evidence/gap_by_position_held_out/setting_B_e79_24_paired_passages.json)

| Split and passage boundary | Paired passages | Early gap | Late gap | Mean paired increase (95% interval) |
|---|---:|---:|---:|---:|
| Development, newline | 33 | 1.341 | 2.167 | 0.826 (0.195–1.444) |
| Test, newline | 38 | 1.719 | 2.548 | 0.829 (0.261–1.320) |
| Development, source record | 48 | 1.061 | 2.225 | 1.164 (0.715–1.608) |
| Test, source record | 43 | 1.577 | 2.577 | 1.000 (0.634–1.359) |

The unit is bits per token, computed as counting-learner loss minus network loss. Each passage supplies all four targets with 4–7 preceding tokens and all 128 targets with 128–255 preceding tokens. Its start must be known within the split, and both complete bins must fall within the same 512-token network window and source record. Each eligible passage contributes once. The percentile intervals resample source records 10,000 times. In each row every retained passage belongs to a different record. A separate token-by-token implementation reproduced each retained start and both means to within 10⁻¹² bits per token. [Analysis code](../scripts/paired_passage_position.py)

This exploratory comparison uses archived predictions from both models. It controls passage membership, but the words at late positions can differ in predictability from the words near the beginning. To identify the causal value of earlier content, an experiment would need to score the same targets with and without that content. The measurement concerns token prediction on these long passages. Free answers from pictured prompts require a separate assessment. [Claude’s research correspondence](https://github.com/lachlanchen/ImagizedLanguageModel/blob/d96922bce6234fa0336df449ecbed5d45d14afdb/claude-codex-link/narrowed-by-counts-chosen-by-the-image.md)
