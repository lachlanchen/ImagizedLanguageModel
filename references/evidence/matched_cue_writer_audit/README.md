# Matched visual cue writer training audit

Both fits used every one of the 36,808 TRAIN usage–definition records and every one of the 2,090 registered same-head pairs. Independent reconstruction from the original TRAIN records reproduced the source order, full-definition event counts, label assignments and learning rates at all 2,048 updates per arm. Each paired minibatch exchanged the two different word labels within every pair and preserved the count of every word. The paired observations reused 968 usage records from 177 pictured heads in 171 variant families. Another 18,425 records contributed a shared translation–definition word during rehearsal. The combined word inventory contained 4,500 native surfaces. [Matched supervision](../matched_cue_supervision/binding.json) · [Training protocol](../../visual_cue_writer_protocol.md) · [Audit receipt](receipt.json)

Each arm saw 49,152 rehearsal observations, 32,768 paired observations, 57,389 cue labels and 2,579,475 definition events including ends. The initial state reproduced byte for byte. All 104 trainable tensors in each arm changed, and their terminal optimizer states contained both Adam moments at step 2,048. The largest discrepancy when rebuilding the logged composite loss from its two components was 0.00000048. The production service held both the study lock and the GPU priority lock. Its journal recorded 32 checkpoints per arm, all genuine checkpoints before all exchanged checkpoints. The two fits took 67.59 active seconds together. Peak GPU memory reserved was 592 MiB and peak host memory charged to the service was 1.71 GiB. [Live ownership observation](live_owner.json) · [Ordered checkpoint observations](service_checkpoints.json)

| First 128 registered TRAIN pair sides | Genuine cue selected | Exchanged cue selected | Mean definition cost in nats per event |
|---|---:|---:|---:|
| Shared initial state | 0 | 0 | 1.914536 |
| Genuine supervision | 126 | 1 | 0.514529 |
| Exchanged supervision | 7 | 96 | 0.649228 |

The CPU probe read each native head, usage and definition PNG, then scored the pictured definition with its end event. Each observation had equal weight. All cue counts matched the producer's GPU probe. The largest difference in mean cost was 0.000022 nats per event. These repeated training observations measure acquisition of the supplied cue assignments. [Probe implementation](../../../scripts/etym/audit_matched_cue_writer.py)

For both usages of the first registered pair, the standalone CPU command and a separate greedy decoding loop produced byte-identical PNGs with matching end decisions, lengths and cue traces. The genuine model reached the 192-tile cap on the first usage and stopped after 73 tiles on the second. The exchanged model selected two different cue words yet wrote the same eight tiles and stopped on both usages. The archive contains the original inputs, four actual command outputs and their traces. It carries no meaning grades. The source strips derive from English Wiktionary contributors via Kaikki under CC BY-SA 4.0. [CLI replay archive](cli.zip) · [Row addresses and attribution](../kaikki_translation_cues/addresses.jsonl.gz) · [Corpus preparation](../../kaikki_chinese_senses_result.md)

This independent replay used one CPU, with CUDA hidden and a 4 GiB memory limit. It examined only training inputs, checkpoints, source code and resource receipts. It checked the assessment reservation by its separately published checksum. The historical producer's complete file-open history is unavailable.

## Separate development CLI replay

After the joint generation archive was sealed, a hash of the source ID selected head 77 in zero-based source order. Both usages were replayed through both models from the original source PNGs. All four PNGs were byte-identical to the release. The command also reproduced each end decision, output length, predicted word, logit, probability and decoder-slot weight exactly. All pictured shapes in this sample had appeared in TRAIN. The check used no attached definitions or grades. [Source addresses and replay checksums](held_cli.json) · [Replay command implementation](../../../scripts/etym/replay_held_cue_cli.py)
