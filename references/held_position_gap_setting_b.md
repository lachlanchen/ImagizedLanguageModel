# How the prediction gap changes through a held-out passage

Across 65,535 test-token predictions the setting-B ordinary network averaged 2.7866 bits per token and the frozen E79 counting learner with 2²⁴ table cells averaged 5.0693. Both models scored the same tokens. This exploratory comparison uses the network's final two-hour checkpoint and the learner after its full pass over 339,389,076 training tokens. [Paired tables for development and test](evidence/gap_by_position_held_out/setting_B_e79_24.json) · [Network alone](evidence/gap_by_position_held_out/setting_B_network.json)

| Preceding tokens since newline | Eligible test targets | Network, bits/token | Learner, bits/token | Learner minus network | 95% interval within bin |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 605 | 5.2052 | 10.7691 | 5.5638 | 5.1482–5.9757 |
| 4–7 | 2,146 | 2.7801 | 4.6689 | 1.8888 | 1.7285–2.0584 |
| 64–127 | 10,710 | 2.6288 | 5.1023 | 2.4735 | 2.3376–2.5944 |
| 128–255 | 9,033 | 2.6863 | 5.1948 | 2.5085 | 2.3766–2.6537 |
| 256 or more | 2,670 | 2.4503 | 4.8100 | 2.3597 | 2.0886–2.6245 |

Between 4–7 and 128–255 preceding tokens, the network's test lead rose by 0.6197 bits per token, or about 33%. The corresponding development gaps were 1.6528 and 2.3938. The largest test gap occurred immediately after a newline. The position-specific comparison retains targets whose most recent newline-delimited segment started inside the network's current 512-token window and after the start of the split. This leaves 46,080 test targets. Intervals resample segments within each bin. The longer bins select longer surviving passages, so this comparison alone cannot identify the causal benefit of extra context. [Requested analysis and source](https://github.com/lachlanchen/ImagizedLanguageModel/blob/d96922bce6234fa0336df449ecbed5d45d14afdb/claude-codex-link/narrowed-by-counts-chosen-by-the-image.md)

Newlines can occur within source records. The test array touched 260 original records and contained 605 newline tokens. Using the recorded document starts instead gives gaps of 1.2451 and 2.5227 bits per token in the same two bins. A separate recount verified all 20 newline-bin counts and paired means across development and test and checked both prediction archives against their original digests. The network-only and paired tables use the same predictions. [Boundary sensitivity and input digests](evidence/gap_by_position_held_out/setting_B_e79_24_recount.json) · [Recount code](../scripts/check_held_position_table.py)

The result motivates testing what a visual writer retains from earlier pictured language. In the usage-to-gloss task, a learned word and frame can express only 81 of 408 attached definitions. A shortlist of source-supported glyphs could guide an open decoder that retains probability for every glyph it can otherwise generate. The test of that design is whether it produces more complete, supported answers when the pictured usage changes. Token prediction alone cannot determine that outcome. [Gloss capacity](usage_planner_capacity_result.md) · [Masked writing outcomes](visual_usage_planner_assessment_result.md)

## Frozen learner with 2²⁵ table cells

On 65,535 test targets, the network averaged 2.7866 bits per token and the counting learner averaged 4.9190 after 339,389,076 training tokens. The passage-position analysis retained 46,080 test targets. [Development and test tables](evidence/gap_by_position_held_out/setting_B_e79_25.json)

Each entry below gives learner minus network in bits per token. Parentheses give the 95% interval from resampling newline-delimited segments within the bin.

| Split and passage boundary | 4–7 preceding tokens | 128–255 preceding tokens |
| --- | ---: | ---: |
| Development, newline | 1.4917 (1.3314–1.6503) | 2.2475 (2.0754–2.4086) |
| Development, source record | 1.1019 | 2.1806 |
| Test, newline | 1.6809 (1.5298–1.8432) | 2.3710 (2.2367–2.5144) |
| Test, source record | 1.0544 | 2.3854 |

The independent recount verified 20 newline bins across both splits. The test targets covered 260 original source records. Longer bins select passages that continue to those positions. [Source-record sensitivity and input digests](evidence/gap_by_position_held_out/setting_B_e79_25_recount.json)
