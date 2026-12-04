# Pictured short-gloss comparator on 48 seal-script families

Qwen3-VL 8B Instruct Q4_K_M returned a normal stop on all 24 development and 24 test requests. Each request supplied one original JPEG of a headword from the 1873 Chen Changzhi edition of the *Shuowen*. Each family contributed one case. The common Traditional Chinese instruction asked for Xu Shen’s opening clause, consisting of one to four Han characters followed by 也. Source identifiers and earlier turns were excluded from the messages. The model’s exposure to this book or its images before this study is unknown. A normal stop describes the serving outcome. Literal agreement with the edition is evaluated separately. [Registered comparison](seal_gloss_qwen_protocol.md) · [Source reservation](evidence/seal_gloss_qwen/reservation.json) · [All 48 responses](evidence/seal_gloss_qwen/responses.json)

| Measured quantity | All 48 requests | Final 47 requests |
|---|---:|---:|
| Summed HTTP wall time | 35.575 s | 31.722 s |
| Server-reported load duration, summed | 10.124 s | 6.896 s |
| Prompt evaluation, summed | 19.130 s | 18.585 s |
| Output evaluation, summed | 1.672 s | 1.617 s |
| Prompt tokens | 54,296 | 53,183 |
| Generated tokens | 252 | 245 |

The first request took 3.853 s, including 3.228 s of server-reported loading. The private server existed for 40.926 s. All 48 post-request measurements reported 10,210,393,456 bytes of model GPU residency, with 33.062 s between the first and last positive observations. The complete unit, including model and release verification, ran for 53.509 s and consumed 47.066 CPU seconds. It exited successfully and released GPU0. The host cgroup enforced a 14 GiB memory limit and zero swap. Its raw memory peak was 15,032,389,632 bytes, one 4 KiB page above the configured limit. The terminal systemd summary reported 10.2 GiB; the two accounting observations are retained separately. [Per-request timing and resource readings](evidence/seal_gloss_qwen/cost.json)

The joint receipt directly binds the native emission seal and both source rosters. The raw archive contains each exact request with the original JPEG, the server response body and the original answer UTF-8. Run `python -m scripts.release_seal_gloss_qwen verify` to check the release locally. This command sends no inference requests. Source images are credited to the Kyoto University Institute for Research in Humanities, NIJL, CODH and DHII under CC BY-SA 4.0. [Terminal receipt](evidence/seal_gloss_qwen/freeze.json) · [Original request and response bytes](evidence/seal_gloss_qwen/raw.zip) · [CODH provenance](shuowen_codh_source_protocol.md)
