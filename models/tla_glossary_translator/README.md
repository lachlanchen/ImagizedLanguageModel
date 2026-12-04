# Translate a pictured Egyptian sentence into German

Start with a horizontal grayscale PNG, 32 pixels high, with one Egyptian sign per 32 × 32 cell and a white cell between words. The CPU reader selects an edition lemma for each word and looks up its German dictionary wording. The **pictured writer** sends Qwen the original image and those wordings. The **cue-only relay** sends Qwen just the ordered word positions and German wordings. Both writers return the complete generated text, a display PNG and a stop record. [Pictured writer](../../scripts/write_tla_glossary.py) · [Cue-only relay](../../scripts/write_tla_cue_relay.py) · [CPU reader](../tla_contextual_reader/README.md)

## Try an original source

This is the first source in the registered development panel, TLA Late Egyptian release row 630 (zero-based). The reader supplied German dictionary wording at positions 1 and 4, respectively `du [Selbst.Pron. sg.2.m.]` and `die [Artikel pl.c.]`. The example was selected by panel order before checking its translation quality. The three images below are original archive members. [Source roster and cue lists](../../references/evidence/tla_lexical_cue_release/plan.json)

![Original Egyptian source strip, Late Egyptian row 630](example/source.png)

| Input to Qwen | Complete returned text | Original answer PNG | Stop |
| --- | --- | --- | --- |
| Egyptian image and contextual cues | `Du hast die [Sache] verloren.` | ![Pictured writer’s German reply](example/pictured.png) | EOS |
| Contextual cues alone | `Du [selbst] die` | ![Cue-only writer’s German reply](example/relay.png) | EOS |

Both calls ended naturally. The relay example illustrates why a natural stop alone cannot certify that a sentence is complete. The 32-source comparison selected sentences where the contextual and focal readers gave different visible German cues. The CPU reader's 433/550 on ambiguous **lemma IDs** concerns a separate word-reading cohort. Whole-sentence German fidelity requires its own reference-assisted assessment. [Word-reading result](../../references/tla_word_reading_assessment_result.md) · [Translation assessment rule](../../references/tla_glossary_assessment_protocol.md) · [Relay assessment rule](../../references/tla_cue_only_assessment_protocol.md)

**The pictured writer failed the registered whole-translation criterion on both panels.** Two masked readers each credited zero complete, naturally stopped German meanings out of 16 development and 16 test sources for each of the four pictured conditions. With contextual cues, the primary reader credited partial meaning on 6/16 sources in each split. The nearest intact training translation received one complete credit on development and zero on test from both readers. [Sealed primary assessment](../../references/evidence/tla_glossary_assessment/result.json) · [First contextual partials and original outputs](../../references/evidence/tla_glossary_assessment/specimens.zip)

In a separate masked reading of the same 32 sources, **the cue-only relay gained one complete development translation and lost none**. On Earlier Egyptian row 1715 it preserved the inventory, including a thousand alabaster vessels and five thousand fowl. The picture-plus-cues reply omitted part of that inventory. The development difference was +6.25 percentage points (95% paired interval 0 to +18.75). On test, both conditions scored 0/16. One returning model reviewer graded both sets of replies and reproduced all 32 earlier whole-meaning decisions on the pictured condition. The study specified no equivalence margin, so the lower prompt cost and the observed scores leave quality equivalence unresolved. [Supplemental assessment](../../references/evidence/tla_cue_only_assessment/result.json) · [Original inventory example](../../references/evidence/tla_cue_only_assessment/specimens.zip)

## Commands

Run these from the repository root. Start with `--plan-only` to save the cue list, original Egyptian PNG and exact request on CPU. Remove that flag to run the local German writer. Give each condition a separate output directory. A finished run includes `answer.utf8`, `answer.png`, the raw HTTP response and `result.json` with stop and timing fields.

```sh
mkdir -p artifacts/e66b_like_text
src=models/tla_glossary_translator/example/source.png

CUDA_VISIBLE_DEVICES=0 python -m scripts.write_tla_glossary \
    --source "$src" --reader-mode context --out-dir /tmp/tla-picture --plan-only

CUDA_VISIBLE_DEVICES=0 python -m scripts.write_tla_cue_relay translate \
    --source "$src" --out-dir /tmp/tla-relay --plan-only
```

For CPU-only word analysis, the following command needs Python, Pillow and the released reader state. It returns all attested candidates and marginal probabilities, original word offsets and available German dictionary senses. The second command applies the CPU routing rule and records the decision in `route.json`. When the nearest Egyptian template meets the rule, the router returns its stored German translation. Otherwise it prepares the pictured Qwen request. All 32 sources in this panel took the Qwen branch. [Word reader state](../tla_contextual_reader/reader.json.gz) · [Nearest-template bank](../tla_analogical_writer/bank.json.gz) · [Router CLI](../../scripts/translate_tla_glossary_assisted.py) · [Frozen routing decisions](../../references/evidence/tla_glossary_routing/plan.json)

```sh
python -m scripts.read_tla_words --source "$src" --output /tmp/tla-words.json
python -m scripts.translate_tla_glossary_assisted \
    --source "$src" --out-dir /tmp/tla-route --plan-only
```

## Local inference assets and cost

Full generation uses the repository's Linux Python environment, its Ollama integration, the fixed Noto Sans CJK display font and one available NVIDIA GPU exposed as `CUDA_VISIBLE_DEVICES=0`. The CLI starts a private loopback server under the repository’s GPU0 lock. The measured runs used Ollama 0.32.6, two pinned CPUs, a 14 GiB host-memory ceiling and zero swap. From the repository root the executable is `../LocalLLM/.local/ollama/bin/ollama` and the shared store is `../LocalLLM/.local/models/ollama`. Both writers restore the same local model, tagged `qwen3-vl:8b-instruct-q4_K_M`. The runner verifies its executable, manifest, configuration and layer hashes before generation. The offline application requires the released reader state and these shared assets. [Pictured execution receipt](../../references/evidence/tla_glossary_translation/freeze.json) · [Ollama model family and tag](https://ollama.com/library/qwen3-vl:8b-instruct-q4_K_M)

The tested manifest starts with `0533d743`. Ollama reported 8.8B parameters and Q4_K_M quantization. The GGUF file contains 6,140,392,672 bytes and is addressed in the shared store as `blobs/sha256-1329cd5ab37e5ef6faef37cd8ff8660ffc96ed5b47b34fddf8eb0912e6c82466`. The CPU word reader occupies 4,581,384 bytes. Across the same 32 requests, removing the image reduced reported prompt tokens from 41,218 to 5,713 and prompt-evaluation time from 3.844 to 0.598 seconds. The model still occupied 10,210,393,456 GPU bytes in both services. [Shared GGUF, 6.14 GB](https://registry.ollama.ai/v2/library/qwen3-vl/blobs/sha256:1329cd5ab37e5ef6faef37cd8ff8660ffc96ed5b47b34fddf8eb0912e6c82466) · [Exact GGUF, binary and font bindings](../../references/evidence/tla_glossary_translation/plan.json) · [Per-request paired costs](../../references/evidence/tla_glossary_relay/cost.json) · [Execution and stopping results](../../references/tla_glossary_relay_result.md)

The Egyptian source is from the *Thesaurus Linguae Aegyptiae* Late Egyptian v19 premium edition, edited by Tonio Sebastian Richter and Daniel A. Werning for the Berlin-Brandenburg Academy of Sciences and Humanities and Hans-Werner Fischer-Elfert and Peter Dils for the Saxon Academy of Sciences and Humanities in Leipzig. The source and rendered derivative retain CC BY-SA 4.0 attribution. The two German replies are model outputs. [Late Egyptian source edition](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-late_egyptian-v19-premium) · [Corpus provenance and reuse](../../references/tla_glossary_translation_data_result.md) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
