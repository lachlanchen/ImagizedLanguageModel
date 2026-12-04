# Runtime of the glossary-only comparator on 48 Egyptian sources

The frozen optical reader and Qwen glossary-only relay returned **48 of 48 responses with EOS** on the same 24 development and 24 test sources assessed for the native phrase writer. Each CPU reader call consumed the original Egyptian PNG. Each Qwen request received only the numbered German dictionary wording from that reader. The inherited system instruction still referred to a pictured Egyptian sentence. The evaluation retained all sources regardless of cue content, response length or wording. [Registered comparator](tla_phrase_relay_protocol.md) · [Frozen native comparison](evidence/tla_phrase_translation/freeze.json) · [Relay output seal](evidence/tla_phrase_relay/freeze.json)

| Measurement | 48 serialized calls on one GPU service |
|---|---:|
| First CPU reader restoration in the serving process | 0.629 s |
| Online CPU projection of all source PNGs into requests | 0.091 s |
| HTTP wall time, including loading charged to requests | 18.769 s |
| Sum of online projection and HTTP wall time | 18.860 s |
| Median per-source projection plus HTTP time | 0.266 s |
| Server lifetime from admission through shutdown | 23.810 s |
| Server-reported prompt / generated tokens | 6,845 / 1,057 |
| Server-reported load / prompt evaluation / generation time | 10.220 / 0.765 / 7.447 s |
| Model memory resident on GPU0 at final observation | 10,210,393,456 bytes |
| Measured host cgroup peak / swap peak at service shutdown | 8,049,139,712 bytes / 0 bytes |

The first request took 3.934 seconds of HTTP wall time, including 3.439 seconds of model-reported load. The 48-call wall-time sum includes that first request. Per-request entries give the actual reader time, HTTP time and server measurements for each source ID. The CPU reader load is measured once after file authentication; the operating-system page cache was shared. Model files, request validation and setup also contribute to the 33.961 seconds from process timing start through server shutdown. The service used GPU0, an RTX 4090 D, with two pinned CPUs, a 14 GiB host ceiling, zero swap and a 20-minute wall limit. It exited normally and released GPU0. [Cost records by source](evidence/tla_phrase_relay/cost.json)

The scorer can recover every actual request, raw HTTP body, complete returned UTF-8, original source PNG and rendered answer PNG. A separate checker reproduced every recorded response image and every paired request timing. It used the existing relay CLI to reproduce the first request in each split from its source PNG. Answer images display generated German text; natural termination and low latency do not establish an accurate whole-sentence translation. Qwen pretraining exposure to the public TLA material is unknown. [Raw wire records](evidence/tla_phrase_relay/raw.zip) · [Development images](evidence/tla_phrase_relay/pixels.zip) · [Test images](evidence/tla_phrase_relay/test_pixels.zip) · [Recount](evidence/tla_phrase_translation_data/relay_recount.json) · [Source editions and license](tla_phrase_translation_data_result.md)
