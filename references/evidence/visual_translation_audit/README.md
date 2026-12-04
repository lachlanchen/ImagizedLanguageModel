# Independent checks on visual translation training

The two students each saw all 59,898 fit links once per epoch for eight epochs. Reconstructing the shuffled row order gave **7,488 updates, 479,184 presentations and 15,400,160 true English glyph and EOS events per arm**. The genuine and permuted arms shared their initial parameter digest, glyph targets, row weights, batch membership and learning rates. The permutation kept the weighted frequency of every teacher index within each domain. Three rows mapped to themselves; seven rows in total retained their original teacher index. [Fit and parameter audit](training.json) · [Partition](../../visual_translation_partition_result.md)

The registered loss compares each predicted sentence vector with every assigned English vector in its batch. Across eight passes this gives 30,664,992 comparisons per arm. Repeated translation indices add 252 positive positions in the genuine arm and 302 in the permuted arm beyond the diagonal. The logged loss agreed with the combination of its three recorded components to within 4.77 × 10⁻⁷ on every update. A separate float64 calculation on the restored students used one actual 64-row batch containing repeated labels and the 58-row final batch of the first epoch for each arm. The largest discrepancy in any of the three weighted terms was 3.51 × 10⁻⁷. The ledgers support a complete exposure and objective-accounting check. Intermediate model activations were unavailable for an independent recomputation of each historical gradient. [CPU recount and scalar objective](../../../scripts/audit_visual_translation_training.py)

The fixed 128-row fit probe gave mean true-translation cosine 0.7782 for the genuine student and 0.6306 for the permuted student on CPU. Their mean native glyph NLLs were 0.6967 and 0.8334. The comparison uses the terminal parameters. The same CPU replay also reproduced the seeded initial state and its probe. These values describe fit behavior; assessing translation requires the reserved sources. [Per-arm measurements and numerical drift](training.json)

The packaged retrieval memory had exactly the same 59,898 source IDs, Chinese ink sequences and English ink sequences as the fit API, in the same order. Each of its 45,040 distinct English images retained the original ID of its first fit occurrence. Every packaged float16 vector equalled that row’s sealed float32 teacher vector after conversion to float16. Both students used the original float32 vectors during training. [Memory receipt](memory.json) · [Memory recount](../../../scripts/audit_visual_translation_memory.py)

## Source-PNG inference replay

Twelve fresh CPU CLI processes reproduced the archived PNG bytes, lengths, stops and complete traces for all six arms on the first source of each domain. The exchanged arm used the next source in the same domain through the ordinary hybrid CLI. The table gives drawn glyph counts. EOS denotes a model stop. The two whole-image retrievals end at the copied image boundary. This checks the two fixed cases against the complete 256-source emission freeze. [Per-output hashes and traces](cli.json) · [Replay code](../../../scripts/replay_visual_sentence_translation.py) · [Frozen generation](../visual_sentence_translation/freeze.json)

| Arm | First Tatoeba source | First Kaikki source | Stop on both |
|---|---:|---:|---|
| Genuine free | 32 | 19 | EOS |
| Permuted free | 42 | 27 | EOS |
| Hybrid | 47 | 27 | EOS |
| Lexical retrieval | 36 | 12 | Copied end |
| Nearest vector retrieval | 40 | 34 | Copied end |
| Exchanged source | 23 | 59 | EOS |
