# Pictured main-subject questions on 45 Huadong pieces

The local Qwen3-VL 8B comparator received one depicted account from each of the 45 Huadong pieces with a strict main-subject label. All 45 requests ended normally. It returned a permitted topic code on 33 and explicitly answered `unavailable` on 12. The question and eight choices were identical throughout. Six pictured accounts came from the earlier literal alignments and 39 from the expanded set. Each PNG matched the native reader’s grayscale rubbing strip byte for byte. [Prospective rule](hyz_topic_qwen_protocol.md) · [Original requests](evidence/hyz_topic_qwen/requests.zip) · [Original answers](evidence/hyz_topic_qwen/raw.zip) · [Parsed responses](evidence/hyz_topic_qwen/responses.json)

The ordered native reader recovered **11/45** edition-derived topics and Qwen recovered **8/45**. Eight accounts were correct only for the native reader, five only for Qwen, three for both and 29 for neither. A per-case recount compared the original HTTP and UTF-8 answers, native rubbing predictions and source annotator’s codes on all 45 distinct pieces. The native advantage was 6.7 percentage points with a paired 95% interval from −8.9 to +22.2 points. The native calls totaled 0.217 s on one CPU and the Qwen HTTP calls totaled 33.484 s. The systems used different supervision, and the interval includes zero. [Joined comparison](evidence/hyz_topic_comparison/result.json) · [All paired cases](evidence/hyz_topic_comparison/cases.jsonl.gz)

| Measured quantity | All 45 | Final 44 |
|---|---:|---:|
| HTTP wall time, summed | 33.484 s | 29.807 s |
| Server load duration, summed | 9.414 s | 6.362 s |
| Prompt evaluation, summed | 18.929 s | 18.350 s |
| Output evaluation, summed | 0.819 s | 0.802 s |
| Prompt / output tokens | 51,368 / 133 | 50,248 / 131 |

The first request took 3.677 s. The server was open for 39.121 s. Post-request observations reported 10,210,393,456 model bytes on GPU0 at all 45 checks, spanning 30.895 s from first to last. The complete unit took 49.934 s from the systemd start record to the terminal summary and consumed 45.984 CPU seconds. The cgroup recorded 14 GiB peak memory and zero swap. Systemd separately reported a 9.9G peak in its terminal summary. The sole service exited and released its GPU lock. [Per-request cost](evidence/hyz_topic_qwen/cost.json) · [Terminal unit accounting](evidence/hyz_topic_qwen/unit.json)

The release binds the native leave-one-piece-out predictions and the earlier source-only selection. An offline replay rechecked all 45 exact requests, response bodies, UTF-8 readings, stop reasons and code decisions. The book supplies the interpreted reference through a separate annotation process. Neither a main-subject label nor its prediction constitutes a translation. Qwen’s pretraining exposure to this material is unknown. [Release receipt](evidence/hyz_topic_qwen/freeze.json) · [Verification code](../scripts/run_hyz_topic_qwen.py) · [Pictured-account provenance](hyz_account_alignment_result.md)
