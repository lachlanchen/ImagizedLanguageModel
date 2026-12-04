# Egyptian–German native phrase writer

Translate a horizontal strip of typeset Egyptian hieroglyphs into a German word-image strip. The default writer groups Egyptian word images by their predicted lemma, part of speech and grammatical gloss. The `ink` control learns a separate phrase table keyed by exact pictured spelling. Both write German by joining words from aligned training examples. The contextual writer tied the exact-spelling writer on complete meanings in both masked panels. Most sentences used the intact-template fallback. The returned trace identifies the original bilingual row and word positions supporting each selected phrase. [Training protocol](../../references/tla_phrase_writer_protocol.md) · [Fit receipt](fit.json)

## Run on a native image

From the repository root with Python, Pillow, NumPy and SciPy, run the following command on the first published training strip.

```sh
python -m scripts.write_tla_phrases \
  --source models/tla_analogical_writer/fit_replay/source.png \
  --mode context --output german.png --trace german.json
```

The source must be a 32-pixel-high grayscale PNG of square native cells, with a white cell between word slots. Multiple white cells preserve the original offsets. Use `--mode ink` for the exact-spelling comparison or `--mode nearest` for the intact optical template. All three run locally on CPU. [Original example input](../tla_analogical_writer/fit_replay/source.png) · [CPU CLI](../../scripts/write_tla_phrases.py)

In Python, call `PhraseWriter.load(directory, modes=("context",))` from `ilm.tla_phrase_writer`, then `predict(png_bytes, "context")`. The result contains the PNG bytes, ordered native word slots, physical cell length, stop, status, complete training-surface membership and selected path. Loading without a modes argument enables all three modes. The public `lattice(png_bytes, mode)` returns every retained edge before beam pruning. [Runtime](../../ilm/tla_phrase_writer.py)

## What the trace establishes

Each selected edge consumes one to three consecutive nonempty Egyptian words and emits up to six German slots. Source intervals in `segments` and witnesses use zero-based nonempty word ranks. The separate `words` list gives the original word slot and half-open physical cell offsets. Witness target and output intervals use zero-based German word slots, including empty slots for additional spaces. `witness.links` lists the fitted anchor for each emitted training slot. These are estimated alignments. The original bilingual row supplies the wording. [FIT data provenance](../../references/tla_translation_data_amendment.md)

A witnessed unaligned Egyptian word can emit zero German slots. Its edge remains in the path and introduces no space. The graph preserves the order of Egyptian spans, while a German phrase preserves its own original internal order. German transition counts score the possible joins. When no path covers the source, the writer returns an intact retrieved translation with status `fallback_nearest` and its `trace.training_id`. Blank input and a winning all-deletion path both return a white 1 × 32 PNG and an `empty` stop, distinguished by `empty_source` and `all_deleted`. A nonempty reply ends with `eos`. A complete path establishes coverage of the input positions. Translation fidelity requires separate evaluation.

## Fit and serving costs

Both tables used the same 12,712 FIT lines from 87 components, containing 65,657 nonempty Egyptian words and 104,823 German slots. The output inventory contains 16,940 distinct native word slots. The contextual reader processed every FIT source before alignment, taking 20.79 seconds including admission and projection. It had previously trained on 63 of the 87 components. Each phrase arm scored 869,105 within-line position pairs in four lexical sweeps per direction. The terminal fit and replay took 31.74 seconds on one pinned CPU. The fit receipt recorded a cgroup peak of 684,515,328 bytes and zero swap. [Reader release](../tla_contextual_reader/README.md) · [Counts and original timings](fit.json)

| Mode | Source phrase keys | Retained edges (deletions) | Model files and receipts, bytes | Restore, s | 16 FIT predictions, ms | First fresh CLI, s |
|---|---:|---:|---:|---:|---:|---:|
| Context | 31,869 | 62,716 (1,506) | 12,994,301 | 1.55 | 55.4 | 1.64 |
| Ink | 36,756 | 69,220 (1,544) | 8,909,347 | 0.95 | 57.1 | 1.56 |
| Nearest | — | — | 5,472,909 | 0.86 | 38.2 | 1.13 |

The 2,122,588-byte shared file contains the ordered German inventory, training sentences used to recover transition counts, and row provenance. The contextual table adds 812,986 bytes and the ink table adds 1,313,850 bytes. All modes load the earlier optical retrieval bank, native German tiles, index and authenticity receipt. The contextual mode also loads the frozen reader. Sizes in the table count each required model file once per mode, including this release's fit receipt. Interpreter, libraries and source code are additional. Times reflect one workstation, the first 16 FIT strips in release order, and warm filesystem caches. Each fresh CLI reproduced both the original probe PNG bytes and the complete trace. [Shared state](shared.json.gz) · [Contextual table](context.json.gz) · [Exact-ink table](ink.json.gz) · [Optical retrieval assets](../tla_analogical_writer/README.md)

## Isolated deployment and first-source replay

Each single-mode bundle below restored in a fresh Python process with local access to only the listed project files. The contextual bundle includes the intact-template retrieval fallback. Loading both phrase arms together adds the exact-ink table once. The totals include the CLI and its four local Python modules. The Python installation, Pillow, NumPy and SciPy are shared environment dependencies. Filesystem caches were warm. [Per-file byte counts, package versions and timings](../../references/evidence/tla_phrase_cli_replay/replay.json)

| Deployment | Project files, bytes | Fresh restore, s |
|---|---:|---:|
| Context with fallback | 13,031,495 | 1.50 |
| Ink with fallback | 8,946,541 | 0.95 |
| Nearest alone | 5,510,103 | 0.67 |
| Context, ink and nearest together | 14,345,345 | 2.07 |

All six fresh CLI invocations reproduced the archived PNG bytes, word slots, stop, training membership and entire trace on the first source of each split. On both sources the two phrase arms fell back to the nearest intact translation. These replays exercise that path on 22-cell and 4-cell German outputs. The synthetic tests also exercise joined spans, native whitespace and witnessed deletions. [Replay script](../../scripts/replay_tla_phrase_cli.py) · [Decoder tests](../../tests/test_tla_phrase_writer.py)

## Translation results

The contextual writer completed a phrase path on 63 of 253 development sentences and 62 of 269 test sentences. It returned the intact nearest translation on the remaining 190 and 207. All 522 outputs stopped with a nonempty PNG. Selected emitting edges used a differently spelled training witness on 41 development and 44 test sentences. The contextual writer produced 63 and 61 complete German surfaces absent from FIT, respectively. Both phrase arms exactly matched an attached German alternative once on development and zero times on test. The nearest-template arm had zero exact matches in either cohort. [Independent native recount](../../references/evidence/tla_phrase_assessment/exact.json) · [Frozen original images and predictions](../../references/evidence/tla_phrase_translation/freeze.json)

Two independently masked model readers judged complete German meanings on 24 reserved sources per split. On development, both readers credited **0/24** contextual replies, **0/24** exact-spelling replies and **1/24** intact nearest replies. On test, the primary reader credited **1/24** in each of the three conditions. The second reader credited **2/24** in each phrase condition and **1/24** for nearest. Within each reader’s assessment, the two phrase arms received whole credit on the same sources. Every credited contextual reply was a complete surface seen in FIT. Among new contextual surfaces in the masked sample, both readers credited zero of seven on development and zero of four on test. Both source-exchange and glossary-relay controls received zero whole credits in each panel. The registered complete-meaning criterion failed on both splits. [Paired scores and reader agreement](../../references/evidence/tla_phrase_assessment/result.json) · [First loss against nearest and first gain against exchange](../../references/evidence/tla_phrase_assessment/specimens.zip) · [Assessment protocol](../../references/tla_phrase_assessment_protocol.md)

The sole exact development answer combined a title from one FIT line with a personal name from another to write “Der Aufseher der Totenpriester Anch-Schepseskaf.” Both phrase arms made that join. This example was selected retrospectively and fell outside the masked panels. On the first masked development loss against retrieval, the contextual writer emitted “Wende bin” where the intact template gave “Wende dich um/ab!” The primary reader credited partial or complete meaning on 9/24 contextual development replies and 8/24 test replies. [Title example, original PNGs and replay](examples/title/README.md) · [Masked assessment and original gains and losses](../../references/tla_phrase_assessment_result.md)

An exhaustive search of the retained phrase edges could reproduce an attached development wording on **3/253** sources for each arm. Two of those sources were common to both. Each arm wrote one of its three reachable wordings. On test, neither phrase table could reproduce an attached wording on any of 269 sources. This ceiling concerns exact reference wording; paraphrases can earn meaning credit. [Independent reachability results](../../references/evidence/tla_phrase_held_capacity/result.json)

On the same 48 masked sources the contextual CPU calls took **0.159 seconds** in total. Projecting the reader’s glossary and requesting German from the local Qwen relay took **18.860 seconds**, including model loading in its first request. The ratios of summed times were 123.1 on development and 112.8 on test. The native model and relay reader were already restored for these request timings; the joint native restore took 2.256 seconds and the relay reader restore 0.629 seconds. The registered combination of tenfold lower latency and superior whole-translation quality failed. [Matched timing and quality accounting](../../references/evidence/tla_phrase_accounting/result.json) · [Timing protocol](../../references/tla_phrase_release_protocol.md)
