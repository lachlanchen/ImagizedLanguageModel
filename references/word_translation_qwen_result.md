# Pictured Qwen translation on the new 32-source word-image panel

A masked model reviewer credited **27 of 32** Qwen3-VL 8B responses with a complete, specific translation of the pictured Mandarin. All 32 retained substantive source meaning and stopped naturally. Five received partial credit only. No call failed, ended at the token limit or returned empty text. The independent count recovered these judgments from the sealed ballot and the actual HTTP responses. [Preregistered comparison](word_translation_qwen_protocol.md) · [Per-source judgments and stops](evidence/word_translation_qwen/joined.json) · [Independent recount](evidence/word_translation_qwen/recount.json)

The first whole response in release order translated **他宁愿星期五去。** as “He would rather go on Friday.” The first response missing whole credit translated **難怪你這麼生氣。** as “It's no wonder you're so upset.” The reviewer credited its grammar and supported meaning, while judging “upset” too broad to retain the source’s specific anger. Both Chinese originals carry Tatoeba contributor credit under CC BY 2.0 France. [First whole response](evidence/word_translation_qwen/specimens/first_success/case.json) · [First partial-only response](evidence/word_translation_qwen/specimens/first_failure/case.json) · [Per-sentence source credits](evidence/word_translation_sources/source_credits.jsonl)

The model received each original native Chinese PNG and the fixed translation instruction. It returned UTF-8 text. The English PNGs display the returned text. All 32 requests, original images, responses, terminations and timings were frozen before the separate masked ballot. The reader had just assessed the same sources in the primary panel and previously read other Chinese translation panels. No English references were provided for this reading. External pretraining exposure to these public Tatoeba sentences is unknown. The primary word-image writer has its own registered comparison. [Frozen input requests](evidence/word_translation_qwen/panel.json) · [Masked packet](evidence/word_translation_qwen/reading/packet.json) · [Displayed PNGs](evidence/word_translation_qwen/pixels.zip) · [Original responses](evidence/word_translation_qwen/raw.zip) · [Sealed ballot](evidence/word_translation_qwen/reading/ballot.json)

| Measurement for all 32 calls | Observed |
|---|---:|
| Prompt evaluation, 35,829 tokens | 13.144 s |
| Generation, 382 tokens | 2.706 s |
| Prompt evaluation plus generation | 15.850 s |
| Model load time, summed over calls | 7.495 s |
| Total server-reported request durations | 26.405 s |
| Client wall time across requests | 26.467 s |
| Private server lifetime including startup and shutdown | 30.625 s |
| Model residency, total and GPU-resident | 10,210,393,456 bytes each |
| GPU0 device capacity | 24,564 MiB |
| Host cgroup peak including file-backed pages / limit | 10 GiB / 10 GiB |
| Host swap charged | 0 bytes |

The single private server used two CPU threads on cores 4 and 5, one RTX 4090 D, a 32,768-token context and a limit of 256 generated tokens per request. Per-call records give token counts and durations in nanoseconds. The active-time figure sums prompt evaluation and generation reported by Ollama. Other server work contributes to the elapsed totals. These inference measurements apply to this installation and source panel. [Performance ledger](evidence/word_translation_qwen/performance.json) · [Original model and file bindings](evidence/word_translation_qwen/freeze.json)
