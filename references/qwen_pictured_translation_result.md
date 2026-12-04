# Translating the same Chinese sources from pixels and from typed text

On the 32 reserved Chinese sources, **Qwen3-VL 8B Instruct produced 23 complete English translations from the original PNGs and 27 from the corresponding typed Chinese**. Each condition retained some substantive source meaning on 31 of 32. All 64 calls returned nonempty text and ended naturally. A single masked model reviewer assessed the complete source proposition, including participants, specificity and unsupported additions. [Registered comparison](qwen_pictured_translation_protocol.md) · [Paired results](evidence/qwen_pictured_translation/result.json) · [Original ballot](evidence/qwen_pictured_translation/reading/ballot.json)

| Source | Sources | Whole, pictured | Whole, typed | Some meaning, pictured | Some meaning, typed |
|---|---:|---:|---:|---:|---:|
| Tatoeba | 16 | 15 | 16 | 16 | 16 |
| English Wiktionary via Kaikki | 16 | 8 | 11 | 15 | 15 |
| **All** | **32** | **23** | **27** | **31** | **31** |

Both conditions succeeded on 22 sources. Only the pictured input succeeded on one, only the typed input on five, and neither on four. The pictured-minus-typed difference was −12.5 percentage points, with a descriptive 95% interval from −28.1 to 0 points across 10,000 paired bootstrap draws stratified by domain. Tatoeba contributed one typed-only success. Kaikki contributed one pictured-only and four typed-only successes. “Some meaning” includes complete translations. [Per-source votes, outputs and termination](evidence/qwen_pictured_translation/reading/joined.json)

## First success and failure in release order

| Condition | Chinese source | Actual English response | Masked judgment |
|---|---|---|---|
| Both, first success | 你想先去哪裡? | Where do you want to go first? | Preserves the listener’s choice of destination and the word “first”. |
| Pictured, first failure | 停止发牢骚吧。 | Stop being a jerk. | Preserves the imperative but changes a request to stop complaining into a personal insult. |
| Typed, first failure | 珍稀動物 | Endangered animals | Preserves “animals” but adds a conservation status. Rarity alone does not establish endangerment. |

The specimen archive contains the original Chinese inputs, rendered responses, exact UTF-8 text and the individual judgments for all four source-ordered selections. The shared success appears in both conditions. [First successes and failures](evidence/qwen_pictured_translation/reading/specimens.zip)

## Inputs, outputs and reviewer scope

The pictured calls used the original 32-pixel-high Chinese strips. The typed calls used their authenticated Chinese readings. Both conditions used the same English-only instruction, a 32,768-token context, temperature zero and a 256-token generation limit. The local Q4_K_M model ran serially on GPU0 through Ollama 0.32.6. Its own visual processor handled the source PNGs. Qwen generated UTF-8 text, which was subsequently rendered for review. The response archive retains the exact HTTP replies and UTF-8 bytes, token counts and timings. The 32 pictured calls took 25.70 seconds in total, including the first model load. The typed calls took 7.96 seconds. [Input and model bindings](evidence/qwen_pictured_translation/plan.json) · [Raw response bytes](evidence/qwen_pictured_translation/raw.zip) · [Per-call records](evidence/qwen_pictured_translation/outputs.json) · [Original and rendered PNGs](evidence/qwen_pictured_translation/pixels.zip)

The 64 responses yielded 48 distinct source–answer cards. The reviewer had already sealed a separate assessment of other translations on the same sources and had reviewed four previous Kaikki gloss panels. The new packet concealed input condition, stop traces, mappings and prior judgments. It contained no attached English translations. The reviewer disclosed uncertainty about the isolated term 荼首. An independent join from native source and answer image hashes recovered all 64 mapped judgments, both domains’ counts, the interval and all first examples. These are descriptive judgments on a reused internal panel. External model pretraining overlap is unknown. [Masked packet](evidence/qwen_pictured_translation/reading/packet.json) · [Source credits](evidence/visual_translation_partition/source_credits.jsonl) · [Freeze receipt](evidence/qwen_pictured_translation/freeze.json)
