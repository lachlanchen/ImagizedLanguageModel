# Answering a pictured passage with an optical reader and Qwen3-0.6B

A 2,136,181-parameter optical reader answered 50 of 96 English passage questions exactly. A frozen Qwen3-0.6B text model, given the exact characters from both PNGs, answered 40. The optical reader selects a continuous passage span. Qwen generates up to 24 answer tokens after two fixed demonstrations. Both checkpoints predate this comparison. The questions came from 96 different SQuAD development passages across 45 articles, disjoint from the earlier page-reuse panel. [Enrollment and model hashes](evidence/visual_reader_fallback/reservation.json) · [SQuAD source and attribution](https://rajpurkar.github.io/SQuAD-explorer/) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B)

| Reader | Exact / 96 | Mean word F1 | Total seconds | Median ms per question |
|---|---:|---:|---:|---:|
| Optical reader alone | 50 | 66.95% | 0.874 | 8.62 |
| Qwen on every question | 40 | 53.15% | 14.084 | 119.59 |
| Optical reader with Qwen fallback | 45 | 57.52% | 13.156 | 122.74 |

The predeclared comparison was the fallback against Qwen on every question. The fallback answered 12 questions locally and called Qwen on the remaining 84. On those 12 it recovered 11 exact answers, compared with six from Qwen. Across the 96, the paired exact-match gain was 5.21 percentage points (95% article-bootstrap interval 1.02–10.87). The F1 gain was 4.38 points (0.63–9.67). Total serving time improved by a factor of 1.071 (1.011–1.146), meeting the registered quality and time criteria. The median individual request took longer because most questions incurred both readers' costs. For this extractive workload the native-only route had the highest observed exact count and the shortest total time. [Registered criteria](visual_reader_fallback_protocol.md) · [Scores and intervals](evidence/visual_reader_fallback/result.json)

Asked when Kenya obtained independence, the optical reader returned “December 1963”. Qwen returned “1963”. Asked which NBC radio network tested new programs, the optical reader returned “Blue Network”, while the fallback used Qwen's “NBC Blue”, an exact reference. All texts, spans, decisions and two timing repetitions are available per question. A separate recount checked the two panels against the original development file and reproduced all three paired intervals. [Answers](evidence/visual_reader_fallback/answers.json) · [Recount](evidence/visual_reader_fallback/recount.json)

The fallback threshold, 0.78890, was the 75th percentile of maximum span probabilities on 256 reserved calibration paragraphs. Their answers played no part in setting it. Each method ran twice in rotating order with warm weights, one CPU inference thread and one RTX 4090 D. Timing includes both PNG reads, each method's actual model calls, and conversion to answer text. Peak PyTorch allocation with both models resident was 1,268,354,560 bytes. File download, process startup, weight loading, queueing and drawing the original benchmark PNGs fall outside these times. The typeface atlas requires the exact rendered font and an aligned grid. The existing public development split, constrained answer format and small Qwen comparator limit generalization to open conversation, other fonts and other model sizes.

For extractive answers run the native reader. To use the fallback, initialize the EquiSymbol submodule, install its Qwen dependencies and supply the pinned local model directory. Choose `--mode qwen` to reproduce the standalone generative comparison.

```bash
EXAMPLE=references/evidence/optical_passage_qa_v1/examples/reserved-correct
python -m scripts.answer_page_with_fallback --mode native \
  --passage "${EXAMPLE}-page.png" --question "${EXAMPLE}-1-question.png"
python -m scripts.answer_page_with_fallback --mode hybrid --device cuda \
  --passage "${EXAMPLE}-page.png" --question "${EXAMPLE}-2-question.png" \
  --qwen /path/to/Qwen3-0.6B
```
