# Running the full count writer from the original PNG

Five fresh CPU runs of `scripts.define_counted_word` reproduced all five frozen answer images, word sequences, lengths and stops. The inputs were the first enrolled DEV and TEST pages, the first enrolled DEV and TEST headwords, and the first missing-page case in release order. Each of the four returned pages matched its archived counterpart byte-for-byte. For the fifth input, *videodensitometer*, it returned the canonical empty answer PNG, zero words and status `analysis_abstained`; the output directory contained no page file. [Official release](../full_definition_count/freeze.json) · [Independent receipt](replay.json)

| Original input | Returned wording or stop | Fresh CLI | Warm median | Fresh peak RSS |
|---|---|---:|---:|---:|
| Four-field DEV · [perishable](four_field/dev/source.png) | [capable of being perish](four_field/dev/cli/answer.png) · EOS | 1.839 s | 41.12 ms | 315.7 MiB |
| Four-field TEST · [cropper](four_field/test/source.png) | [the person who is the member of the crop](four_field/test/cli/answer.png) · EOS | 2.135 s | 83.97 ms | 316.1 MiB |
| Headword DEV · [nonartillery](unlisted/dev/source.png) | [not artillery](unlisted/dev/cli/answer.png) · EOS | 2.464 s | 35.17 ms | 349.5 MiB |
| Headword TEST · [hemiforebrain](unlisted/test/source.png) | [21-word answer](unlisted/test/cli/answer.png) · EOS | 2.653 s | 226.87 ms | 354.6 MiB |
| First missing page · [videodensitometer](unlisted/first_missing/source.png) | [Abstention](unlisted/first_missing/cli/answer.json) · zero words | 2.374 s | 0.31 ms | 349.2 MiB |

The supplied four-field pages matched the original head, base, affix and base gloss when rendered from the source roster. Each standalone head matched the original headword archive. For the two recovered pages, the verification checked every byte against both the count release and the earlier source-only page archive. Target definitions and semantic grades stayed outside this deployment replay. [DEV recovered page](unlisted/dev/cli/page.png) · [TEST recovered page](unlisted/test/cli/page.png)

### Deployment cost

The four-field route ran from **1,717,545 project bytes**. These comprise the 1,641,668-byte full count table, its 1,587-byte fit receipt and 74,290 bytes across 15 imported Python modules. The head-only route ran from **14,485,821 project bytes**, adding the 1,990,889-byte morphology rules, their 1,787-byte fit receipt and the 10,775,600-byte Princeton WordNet archive for spelling and base-sense lookup. The four-field process imports headword and training code through the shared entry point, although it opens only the count table and receipt. Both routes use Python 3.10.13, NumPy 2.2.6, Pillow 10.4.0 and the 343,140-byte DejaVu Sans Mono font. Neither loaded Torch. The receipt lists imported third-party files, memory-mapped files and the font separately from project assets. [File sizes, hashes and runtime inventory](replay.json)

Each fresh time includes interpreter startup, restoration, reading the original PNG and writing all answer files. The filesystem cache was warm. Warm medians cover three repeat calls from input bytes to output images with the models already loaded and the same input seen once; repeated headword calls can reuse the spelling and base-sense caches. The complete check took 25.56 seconds on one pinned CPU under a 2 GiB memory limit with swap disabled. [Reproducer](../../../scripts/replay_full_definition_count_cli.py)

Run each command from the repository root with a new output directory.

```sh
python -m scripts.define_counted_word references/evidence/full_definition_count_cli/four_field/dev/source.png --out-dir count-page
python -m scripts.define_counted_word references/evidence/full_definition_count_cli/unlisted/dev/source.png --head-only --out-dir count-head
```

Source morphology derives from English Wiktionary contributors via Kaikki/Wiktextract (CC BY-SA 4.0). Base glosses are from Princeton WordNet 3.0. [Source credits](../../affix_definition_data_protocol.md) · [WordNet licence](WORDNET-LICENSE.txt)
