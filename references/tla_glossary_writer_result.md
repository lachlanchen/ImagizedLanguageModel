# Translating a pictured Egyptian sentence with German dictionary cues

The local Qwen3-VL 8B writer returned text for **all 128 German translation requests**. The 32 original Egyptian images were each submitted four times. All four requests used the same image and translation instruction, while the ordered dictionary cues came from the contextual reader, the isolated-word reader, a different source, or an empty list. The contextual and focal cue lists differed on every selected sentence. The eligible pool contained 191 of 359 development sources and 200 of 371 test sources. Each panel selected 16 distinct components. The findings apply to that selected population. [Source release and selection](evidence/tla_lexical_cue_release/freeze.json) · [Independent reservation](evidence/tla_glossary_assessment/reservation.json)

| Dictionary cues | Development natural stops / caps | Test natural stops / caps |
| --- | ---: | ---: |
| Contextual reader | 16 / 0 | 15 / 1 |
| Focal reader | 16 / 0 | 15 / 1 |
| Exchanged contextual list | 14 / 2 | 16 / 0 |
| Empty list | 11 / 5 | 14 / 2 |

There were 117 natural stops, 11 responses at the 128-token cap and zero failed calls. All capped texts are preserved through their last returned character. Stop counts measure how generation ended. Whole-sentence fidelity requires the separate reference-assisted assessment. Qwen's original training exposure to these public sentences is unknown. [Development responses](evidence/tla_glossary_translation/emissions.json) · [Test responses](evidence/tla_glossary_translation/test_emissions.json) · [Meaning rubric](tla_glossary_assessment_protocol.md)

## Translate an image

Supply a native 32-pixel-high grayscale PNG of the Egyptian sentence, with signs in edition order and a white cell between words. The command below restores the lexical reader, selects German dictionary wording, sends the original image and those cues to the pinned local Qwen model, and writes the response. The CLI uses the repository's local Ollama installation and model store. [Translation CLI](../scripts/write_tla_glossary.py) · [Lexical reader](../models/tla_contextual_reader/README.md)

```sh
CUDA_VISIBLE_DEVICES=0 python -m scripts.write_tla_glossary \
    --source egyptian.png --reader-mode context --out-dir translation
```

Use `--reader-mode focal` to use only the pictured word itself in selecting dictionary wording. Use `--cues glossary.json` for an externally materialized list, or omit both flags for empty cues. The JSON pairs a one-based word position with its ordered list of German wordings. `--plan-only` writes the original image, selected cue array and request JSON on CPU. A complete run also writes `answer.png`, the exact `answer.utf8`, the returned HTTP body, stop status and model timings. The answer image displays the returned text. Reopening an attempted output directory preserves its original result. [Prompt, model assets and settings](tla_glossary_writer_protocol.md)

## Release verification and cost

The pre-call plan binds all 128 request bodies by SHA-256. The archive contains the exact transmitted JSON, HTTP response and answer UTF-8 for every address. Source and answer PNGs are stored by SHA-256 in the corresponding split archive. CPU verification rebuilt every request from the recipient's original PNG and cue list and re-rendered each reply. A separate read of the raw bodies recovered all 128 distinct request hashes, per-arm stops, token counts and model durations. [Request plan](evidence/tla_glossary_translation/plan.json) · [Request and response bytes](evidence/tla_glossary_translation/raw.zip) · [Development PNGs](evidence/tla_glossary_translation/pixels.zip) · [Test PNGs](evidence/tla_glossary_translation/test_pixels.zip)

One private Ollama 0.32.6 server ran on a GeForce RTX 4090 D with two pinned CPUs. Elapsed time from admission to the last residency measurement was 90.90 seconds. The service used 90.90 CPU seconds through exit. Peak memory recorded inside the cgroup reached its 14 GiB limit, with zero swap. The resident model occupied 10,210,393,456 GPU bytes at the last check. Across all responses, Ollama reported 162,718 prompt tokens, 4,536 generated tokens and 74.34 seconds of cumulative request duration. After shutdown GPU0 showed 19 MiB occupied. [Joint release and resource receipt](evidence/tla_glossary_translation/freeze.json)

This command verifies the release locally on CPU.

```sh
python -m scripts.freeze_tla_glossary verify \
    --cue-freeze-sha256 53a80c6f9cad60e1b03eb787248e50f7165fe495a7a71258376c562958f9b38c
```
