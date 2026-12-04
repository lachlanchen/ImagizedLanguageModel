# Asking a pictured language model to choose among eight Egyptian lemmas

The native reader recovered **19/48** exact edition lemma IDs. Giving Qwen3-VL 8B the original pictures and the native top eight yielded **8/48**. All eight were already correct in the native first choice. Qwen returned a single permitted letter and stopped naturally on all 48 requests. It kept the native reader’s first choice on 7/24 development words and 8/24 test words. Each request supplied the complete original line image, its separate focal crop, the focal position and eight native-reader candidate IDs with their actual FIT dictionary records. Candidate order was independently hash-shuffled for each word. The edition references remained closed through the last response. [Selection and instructions](tla_open_form_qwen_protocol.md) · [Original requests](evidence/tla_open_form_qwen/requests.zip) · [Response seal](evidence/tla_open_form_qwen/freeze.json)

| Exact edition lemma | DEV (24) | TEST (24) |
|---|---:|---:|
| Edition ID among the eight candidates | 13 | 14 |
| Native first choice correct | 10 | 9 |
| Qwen choice correct | 4 | 4 |
| Native correct, Qwen incorrect | 6 | 5 |
| Native incorrect, Qwen correct | 0 | 0 |

All 48 occurrences had aligned edition labels. The list omitted the attached ID on 21, leaving 27 cases in which either model could choose it. The 48 components were selected prospectively from previously assessed translation sources. The endpoint measures recovery of the publisher’s lemma ID from a supplied list. It supplies no grade for a freely generated reading or sentence translation. [Independent assessment and paired join](evidence/tla_open_form_qwen_assessment/result.json)

## Measured request cost

| Serial wall time in seconds | All 48 | 47 after the first request |
|---|---:|---:|
| Native ordered reader, whole line | 0.256 | 0.248 |
| Formatting candidate records and encoding the two images | 0.013 | 0.012 |
| Qwen HTTP request and response | 76.094 | 71.678 |
| Native reader plus formatting and Qwen | **76.362** | **71.939** |

The extra model increased total measured request time by a factor of 298.8 across all 48 cases and 290.0 after the first. The standalone native reader and the first stage of each reranked request used the same real CPU prediction. Its cold restore took 1.491 s, with a further 0.042 s to open the auxiliary dictionary for constructing the requests. The first HTTP request took 4.415 s. The server reported 188,766 prompt tokens and 96 generated tokens in total, 48.766 s of prompt evaluation and 0.482 s of token generation. The fitted native model and the pretrained GPU model have different training histories and hardware. These serial serving times measure the cost of this particular deployment. [Per-word timings and server returns](evidence/tla_open_form_qwen/cost.json)

The complete service ran for 98.132 s and used 92.965 CPU seconds across two pinned CPU cores. Peak host memory was 14 GiB, with zero swap. The private server lived for 82.824 s including startup and teardown. Its API reported 10,210,393,456 bytes of GPU-resident model memory. The first and last positive, post-request residency observations were 73.591 s apart. The server stopped at completion and released GPU0. [Service-manager exit receipt](evidence/tla_open_form_qwen/service_exit.json)

## Inspecting a fixed request

The first reserved DEV case asks about word five of row 931 in the Late Egyptian edition. Its native winner and attached edition label were both ID `156680`. Qwen returned `C`, assigned to ID `156610`. The exact HTTP request contains both native PNGs encoded as base64 and the records attached to letters A through H. The following commands recover the original request and response without a model call. [Release ledger](evidence/tla_open_form_qwen/dev.emissions.json) · [Original image archive](evidence/tla_open_form_qwen/pixels.zip)

```sh
unzip -p references/evidence/tla_open_form_qwen/raw.zip dev/00/choice.request.json
unzip -p references/evidence/tla_open_form_qwen/raw.zip dev/00/choice.utf8
```

The native word images and attached edition metadata derive from CC BY-SA 4.0 TLA data. The training dictionary preserves its edition-specific wordings and source credits. Qwen’s prior exposure to the editions is unknown. [Source credits and FIT coverage](tla_open_form_data_result.md) · [Archived HTTP and UTF-8 responses](evidence/tla_open_form_qwen/raw.zip)
