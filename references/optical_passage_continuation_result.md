# Additional supervision improved pictured passage reading

The existing reader trained for 3,000 additional updates on its 53,867 original training questions. This added 144,000 presentations, keeping both the architecture and the 1,900,594-parameter optical encoder fixed. Feature preparation took 5.46 seconds and optimization took 27.25 seconds on one RTX 4090 D. Peak PyTorch allocation during optimization was 240,383,488 bytes. The model has 2,136,181 parameters in all. [Protocol](optical_passage_continuation_protocol.md) · [Checkpoint](../models/optical_passage_continued/README.md)

| Evaluation | Questions | Exact before → after | Mean word F1 before → after |
|---|---:|---:|---:|
| Primary, development passages outside the two timing panels | 5,511 | 2,705 → 2,776 | 60.92% → 62.08% |
| All eligible development questions | 6,389 | 3,114 → 3,206 | 60.61% → 61.83% |
| Reserved training articles | 1,957 | 872 → 876 | 59.78% → 59.90% |

The primary exact-match gain was 1.29 percentage points (paired 95% interval 0.33–2.25). The F1 gain was 1.16 points (0.36–1.94). Both meet the predeclared criterion. On the reserved training articles both intervals include zero. Entire articles were held out of fitting. This study revisits a previously evaluated public development set. The primary analysis removes every passage in the two recent serving panels. It resamples its 47 articles together. [All selections and scores](evidence/optical_passage_continued/decisions.json.gz) · [Paired intervals](evidence/optical_passage_continued/result.json)

On the Warsaw passage, the continued reader correctly answered which archdiocese the city is the seat of, returning “a Roman Catholic” against the reference “Roman Catholic”. The original returned “right bank”. Asked when the Warsaw Uprising began, the continued reader returned “July 1944” and lost the original's correct “1 August 1944”. These are the first exact gain and loss in primary source order. [SQuAD dataset and attribution](https://rajpurkar.github.io/SQuAD-explorer/)

On the same 32 pictured questions, one warm CPU thread took a median 31.64 ms with the original reader and 31.59 ms with the continued reader, from opening both PNGs through writing the answer PNG. All 64 span decisions matched their respective archived evaluations. This comparison supports higher measured extractive accuracy at similar latency. Dialogue, free generation and unseen typefaces require separate tests. [Individual timings](evidence/optical_passage_continued/cpu.json)
