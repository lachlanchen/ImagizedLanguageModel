# Visual coordination endpoint writer

Given an aligned English source PNG, the writer can split a coordination and repeat an initial sequence of word images at the start of the second clause. Two learned scores choose where to split and where to stop copying. When the site score falls below its decision threshold, the writer returns the released WikiSplit boundary writer’s reply. A white row separates clauses in the answer PNG.

From the repository root, use a new output filename.

```sh
python -m scripts.write_coordination_endpoint \
  models/optical_event_arguments/examples/band_source.png /tmp/band-endpoint.png
```

The default arm is `learned`. Use `--arm one_word` for the matched endpoint control or `--arm boundary` for the frozen comparator. Inputs use the project’s aligned 32 × 32 native glyph cells. The CLI loads the trusted local endpoint pickle and the released boundary network and operation bank. The endpoint, frozen fallback weights, operation bank and fallback configuration occupy 4,956,814 bytes in total (4.73 MiB). The Python runtime and libraries are additional. The 4,196,994-byte checkpoint has SHA-256 `25539f8289ebee76e6397687f303915e47131305f850f9d2c22c5c9c90358635`. [CLI](../../scripts/write_coordination_endpoint.py) · [Boundary model](../visual_clause_boundary/) · [Byte replay receipt](../../references/evidence/coordination_endpoint/cli_replay.json)

The estimator learned from 62,841 sampled DiscoFuse Wikipedia training families. On 512 previously unused validation source images it exactly matched 331 full reference revisions, compared with 49 for each comparator. On 274 of 304 multiword positives it matched both the original and source-edited references. The gold opening is a substring found in the rule-generated revision. It can include an auxiliary that changes the source meaning, as in the band output “The band was left”. This benchmark measures copying and reference reproduction. [Study and limits](../../references/visual_coordination_endpoint_result.md) · [Band answer PNG](../../references/evidence/coordination_endpoint/examples/band-learned.png)

The underlying Wikipedia material is credited to Wikipedia contributors via DiscoFuse under CC BY-SA 3.0. The project rendered sources into native glyph images and generated clause revisions and controlled word substitutions. [DiscoFuse](https://github.com/google-research-datasets/discofuse) · [License](https://creativecommons.org/licenses/by-sa/3.0/)
