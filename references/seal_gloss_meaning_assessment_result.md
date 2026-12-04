# Meaning of the returned Shuowen gloss on 48 seal crops

On the original 48-family panel, both masked readers credited the learned open-gallery reader with the complete opening sense on **29/48** crops, the fixed optical open-gallery reader on **11/48**, the closed learned reader on **0/48**, and Qwen on **2/48**. Literal matching had counted 29, 10, 0 and 0, respectively. The three additional credits identify exactly where semantics affected the comparison. [Original literal results](evidence/seal_gloss_cost/result.json) · [Semantic assessment](evidence/seal_gloss_meaning_assessment/result.json)

| System | DEV literal | DEV whole / partial / none | TEST literal | TEST whole / partial / none |
|---|---:|---:|---:|---:|
| Open learned | 16 | 16 / 1 / 7 | 13 | 13 / 0 / 11 |
| Open optical | 5 | 6 / 1 / 17 | 5 | 5 / 0 / 19 |
| Closed learned | 0 | 0 / 2 / 22 | 0 | 0 / 0 / 24 |
| Qwen | 0 | 0 / 3 / 21 | 0 | 2 / 0 / 22 |

Each split contains 24 distinct families. The table gives the primary ballot. The second reader agreed on every whole judgment and differed on one Qwen answer on TEST, giving 2 whole, 1 partial and 21 none. All 48 Qwen responses reached EOS, and every native retrieval returned its full stored clause. Consequently every visible whole answer also earned stopped-whole credit. [Primary ballot](evidence/seal_gloss_meaning_assessment/primary.ballot.json) · [Second ballot](evidence/seal_gloss_meaning_assessment/secondary.ballot.json) · [Answers, stops and reasons](evidence/seal_gloss_meaning_assessment/judgments.jsonl.gz)

## Where meaning changed the score

| Head | Recorded opening | Complete returned text | Judgment by both readers |
|---|---|---|---|
| 禎 | 祥也 | 吉也 (open optical, DEV) | The substitute expresses auspiciousness. The second reader noted that 吉 is broader if 祥 is taken specifically as an auspicious omen. |
| 親 | 至也 | 親，至也 (Qwen, TEST) | The reply gives the correct head followed by the entire recorded gloss. |
| 禠 | 福也 | 福，佑也 (Qwen, TEST) | The reply gives 福 explicitly. Both readers treated 佑 as consistent with the sense of blessing. |

Both readers retained whole credit for every literal hit. For 釭, both gave Qwen's 金器也 partial credit. It identifies a metal object but omits its place in a wheel hub. Their sole disagreement was Qwen's 木在宀下也 for 榛, whose entry opens 木也. The primary reader saw a description of how the character is constructed. The second credited 木 as a partial indication of the tree category, while flagging the added location. [Case-level judgments and original crop addresses](evidence/seal_gloss_meaning_assessment/judgments.jsonl.gz)

## Paired family comparisons

The four counts in each cell give **both whole / first system only / second system only / neither**. Differences and percentile 95% intervals are in percentage points, first system minus second. The two ballots gave identical paired whole outcomes. Each interval resamples the 24 families within its split 10,000 times, preserving each family's pair of replies. [Registered analysis](seal_gloss_meaning_assessment_protocol.md) · [Independent recount](evidence/seal_gloss_meaning_assessment/recount.json)

| First and second system | DEV counts | DEV difference (95% interval) | TEST counts | TEST difference (95% interval) |
|---|---:|---:|---:|---:|
| Open learned, open optical | 6 / 10 / 0 / 8 | +41.7 (+20.8, +62.5) | 5 / 8 / 0 / 11 | +33.3 (+16.7, +54.2) |
| Open learned, closed learned | 0 / 16 / 0 / 8 | +66.7 (+45.8, +83.3) | 0 / 13 / 0 / 11 | +54.2 (+33.3, +75.0) |
| Open learned, Qwen | 0 / 16 / 0 / 8 | +66.7 (+45.8, +83.3) | 2 / 11 / 0 / 11 | +45.8 (+25.0, +66.7) |
| Open optical, closed learned | 0 / 6 / 0 / 18 | +25.0 (+8.3, +41.7) | 0 / 5 / 0 / 19 | +20.8 (+4.2, +37.5) |
| Open optical, Qwen | 0 / 6 / 0 / 18 | +25.0 (+8.3, +41.7) | 1 / 4 / 1 / 18 | +12.5 (−4.2, +29.2) |
| Closed learned, Qwen | 0 / 0 / 0 / 24 | 0.0 (0.0, 0.0) | 0 / 0 / 2 / 22 | −8.3 (−20.8, 0.0) |

This was a retrospective reading of the original cost panel, chosen after the literal results were known. The new protocol preceded the two semantic ballots. The 192 case–system records yielded 156 distinct visible cards after merging identical answers only within a case. The two readers agreed on 79/79 DEV cards and 76/77 TEST cards across the three fidelity categories (pooled Cohen's κ = 0.984). Both were model readers familiar with Classical Chinese dictionary conventions and new to the assessment. They used the supplied head, opening, full Xu entry and original crop. Neither could verify pretraining exposure to the edition. The outcome measures fidelity to that recorded dictionary sense. The open systems could retrieve stored glosses from a labelled reference gallery; Qwen received the crop and a request for its opening. [Original system and gallery scope](seal_gloss_reader_result.md) · [Sealed review materials](evidence/seal_gloss_meaning_assessment/packet_seal.json)

The source crops come from the 1873 Chen Changzhi edition held at Kyoto University, via the Seal Character Dataset, NIJL, CODH and DHII (CC BY-SA 4.0). Xu Shen's text, revised by Xu Xuan and colleagues, was checked against the Shuowen.org digital transcription (Apache-2.0). [Source edition, verification and attribution](shuowen_codh_source_result.md)
