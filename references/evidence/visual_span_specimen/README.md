# Carrying inscription images through a learned English sentence plan

The flexible writer reproduced both target clauses on both views for **41 of 250 exchange families** and kept both witnesses in their required clauses for **177 of 250**. The same families succeeded with modern print and oracle-bone ink. Six hedge-deletion families from the original 256 had no exchange witnesses. There were no image collisions. The measurement concerns the position and identity of two substituted images in English sentences. [Registration](../../visual_span_specimen_protocol.md) · [Case records and paired counts](result.json)

| Writer | Historical exact, both views | Historical binding, both views | Historical replies equal direct substitution into both English replies | Agreement where both English replies used a learned rule |
|---|---:|---:|---:|---:|
| Flexible | 41/250 | 177/250 | 248/250 | 231/232 |
| Fixed width | 20/250 | 106/250 | 250/250 | 118/118 |
| Literal reader | 0/250 | 0/250 | 250/250 | No eligible families |

On family 32902 the flexible writer lost its original-view rule after substitution. On family 32936 it selected a different rule on the exchanged view. Modern and historical substitution produced these same two disagreements. The literal reader carried the images through copying while returning a single group on every view. [All three presentations](result.json)

## Images and reproduction

[examples.zip](examples.zip) contains the six specimen images and the original PNGs for family 32779, the first historical both-exact flexible success with two learned rule applications, and family 32768, the first historical flexible failure. Each family includes both source versions, all three presentations, the two-clause targets and all three writers’ replies.

The first nonempty oracle-bone rows for 言 and 中 were 61020 and 3062 respectively, counted from zero in the released parquet. Each packed specimen contains 64 × 64 bits, row-major, most significant bit first, with one denoting ink. Averaging each 2 × 2 block yielded one 32 × 32 ink-density tile. Both tiles were absent from the learned literal palette. EVOBC credits Guan et al. and uses CC BY-NC-SA 4.0. The English inputs derive from DiscoFuse Wikipedia under CC BY-SA 3.0. [Glyph dataset card](../../../datasets/ilm_etym/README.md) · [English fit receipt](../visual_span_grammar/result.json)

The complete lossless archive is stored locally at `artifacts/visual_span_specimen/outputs.zip`. Its 4,379 distinct PNGs include every failure. Look up a family in `cases` in the result file, select a presentation, then the original or exchanged view. Each image digest names a ZIP member `<sha256>.png`; `transported_english` is the comparator obtained by substituting directly in the corresponding original reply.

To rebuild the archive from the public fit images, witness offsets, deployed grammar and specimen parquet, run the following from the repository root with the recorded Noto font installed. Use a new output directory. The command verifies the case records, selected examples and complete archive against the frozen hashes. [Replay script](../../../scripts/evaluate_span_specimens.py)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.evaluate_span_specimens --replay /tmp/visual-span-specimen-replay
```

The complete archive SHA-256 is `d630b62c2c7107815f500df1f34a2b53a5c65c3a69371cfc7bef6413e53e4148`.
