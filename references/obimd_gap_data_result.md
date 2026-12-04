# Two-sign gaps in OBIMD inscription facsimiles

The release contains 7,215 inscription groups with an interior pair of adjacent annotated, pictured signs and a surviving pictured sign immediately on each side. Each source PNG preserves the original positions, with a gray cell in each hole and a white cell at each missing crop. A separate implementation checked all 64,350 positions in the released strips against the original inscription JSONL and packed facsimile Parquet. It recovered the same 7,215 groups and mask starts and verified the original address and bitmap for every training exemplar. [Registration](obimd_gap_data_protocol.md) · [Preparation receipt](evidence/obimd_gap_data/preparation.json) · [Raw recount](evidence/obimd_gap_data/recount.json)

| Split | Groups | Pieces | Components | Visible pictured positions | Missing crop positions | Both hidden IDs have training exemplars |
|---|---:|---:|---:|---:|---:|---:|
| Training | 5,733 | 4,419 | 4,310 | 37,256 | 2,578 | 5,733 |
| Development | 803 | 588 | 525 | 5,159 | 310 | 788 |
| Test | 679 | 562 | 550 | 4,276 | 341 | 668 |

Of 21,941 original groups, 4,791 had another group type, 7,847 were shorter than six positions and 2,088 had no qualifying window. Among groups of eligible type and length, 8,026 positions lacked a glyph ID and 44 had ambiguous matching bitmaps. Both counted as missing images. The address-based choice considered all 25,756 training, 3,682 development and 2,924 test windows. Each admitted group contributes exactly one masked pair.

Piece identifiers, complete ordered native-label sequences, complete bitmap sequences and complete masked PNGs had zero cross-split overlap. The largest component contributed 128 groups. At individual crop level, training and development shared one distinct bitmap, development and test shared one, and training and test shared zero. These counts include crops in the holes. The facsimiles had been available in the project's earlier public glyph collection. Separation applies to this group-level release.

Training supplies 1,327 distinct editorial sign IDs with 1,327 distinct exemplar bitmaps across 44,469 annotated, pictured positions. The most common IDs carry the supplied readings 卜 (3,219 occurrences), 貞 (2,920), 王 (1,433), 于 (1,227) and 其 (1,089). Fifteen development pairs and eleven test pairs contain one ID outside the exemplar inventory. They remain in the cohorts. Sign identity follows the edition. A reading can be missing, a private-use code point or another character without an assigned Han reading in the runtime Unicode database. Corpus coverage alone establishes neither decipherment nor success at predicting a hidden pair. [Exemplar addresses and reading counts](evidence/obimd_gap_data/train.exemplars.json)

## Using the release

Use `scripts.etym.obimd_gap_data.inputs("dev")` or `inputs("test")` for ordered source-only records. Each contains the stable ID, piece, component, corpus line and group ordinal, position count, zero-based mask start and original masked PNG bytes. The ready-made PNG archives are indexed by the SHA-256 in each split's source manifest. `train_sequences()` yields position-aligned edition IDs, optional readings and packed crops. `exemplars()` returns each training sign's first pictured occurrence in release order. Development and test answers reside in separate local archives. The assessment joins them after authenticating the joint two-cohort emission release. [Loader and codec](../scripts/etym/obimd_gap_data.py) · [Native images and manifests](evidence/obimd_gap_data/) · [Assessment protocol](obimd_sign_pair_assessment_protocol.md)

The inscription annotations, character table and hand-drawn facsimiles come from the Oracle Bone Inscriptions Multi-modal Dataset, KLOBIP/OBIMD, under CC BY 4.0. The repository extracted each addressed crop, normalized it to 64 × 64 binary pixels, assembled strips in the supplied reading order and replaced two positions with gray. The source manifest identifies the three upstream files by URL and SHA-256. [Upstream dataset](https://huggingface.co/datasets/KLOBIP/OBIMD) · [License](https://creativecommons.org/licenses/by/4.0/) · [Upstream file hashes](../datasets/ilm_etym/sources.json) · [Crop preparation](../scripts/etym/build_glyphs.py)

## Restored-model CLI replay

Six new single-threaded CPU processes reproduced the joint release exactly on the first source of each held roster, using the learned writer, optical counts and position frequencies. Every answer PNG matched byte for byte. Every predicted label, top-five joint pair, top-five marginal sign and reported log probability matched its published trace. Each drawn sign also matched its addressed training exemplar pixel for pixel. This verifies inference for the six selected outputs. Reference accuracy belongs to the separate held assessment. The replay consumed 13.368 CPU seconds and peaked at 440.8 MiB of cgroup memory. [Replay receipt](evidence/obimd_pair_cli_replay/receipt.json) · [Replay code](../scripts/replay_obimd_pair_cli.py)

| First piece | Positions | Zero-based mask start | Source and three original-scale answers |
|---|---:|---:|---|
| Development H10152 | 7 | 4 | [Masked source](evidence/obimd_pair_cli_replay/dev/source.png) · [Learned](evidence/obimd_pair_cli_replay/dev/learned.png) · [Optical count](evidence/obimd_pair_cli_replay/dev/optical_count.png) · [Position frequency](evidence/obimd_pair_cli_replay/dev/position_frequency.png) |
| Test H10030 | 10 | 5 | [Masked source](evidence/obimd_pair_cli_replay/test/source.png) · [Learned](evidence/obimd_pair_cli_replay/test/learned.png) · [Optical count](evidence/obimd_pair_cli_replay/test/optical_count.png) · [Position frequency](evidence/obimd_pair_cli_replay/test/position_frequency.png) |

Repeat all six calls from the repository root with the published checksum.

```sh
python -m scripts.replay_obimd_pair_cli --freeze-sha256 23c703cf823d61a9a5d75176045b7c997afabad6f64fc0ac984c657270852822
```
