# Replaying the count-based definition writer from a PNG

The public CPU command reproduced all six archived answer images, word sequences, lengths and stops for the first enrolled development and test pages. Each run used a fresh interpreter and an isolated directory containing one fitted mode. Both four-row input pages also reproduced byte-for-byte from the original source fields. Selection followed the frozen panel order and used no target definitions. [Signed generation release](evidence/definition_count_writer/freeze.json) · [Replay receipt](evidence/definition_count_cli/replay.json)

On the development page, *bellicoseness*, all three modes wrote “the quality of being bellicose” and stopped after five words. On the test page, *agonal*, the ordered writer returned “a agon” and stopped after two words. The bag and plain modes repeated a phrase until the 48-word limit. These are complete mechanical replays of the released outputs. [Development input](evidence/definition_count_cli/dev/source.png) · [Ordered answer](evidence/definition_count_cli/dev/ordered/answer.png) · [Test input](evidence/definition_count_cli/test/source.png) · [Ordered](evidence/definition_count_cli/test/ordered/answer.png) · [Bag](evidence/definition_count_cli/test/bag/answer.png) · [Plain](evidence/definition_count_cli/test/plain/answer.png)

| Mode | Single-mode project bytes | Fresh CLI, DEV / TEST | Warm prediction, DEV / TEST |
|---|---:|---:|---:|
| Ordered | 1,353,225 | 0.813 / 0.770 s | 25.79 / 12.75 ms |
| Bag | 1,371,025 | 0.771 / 1.013 s | 18.75 / 144.12 ms |
| Plain | 1,287,943 | 0.807 / 1.179 s | 20.01 / 150.99 ms |

Fresh timings include startup, table authentication and loading, optical decoding, generation, and writing the PNG and JSON. The filesystem cache was warm. Warm timings are medians of three predictions with the table and page bytes already in memory, including optical decoding and PNG rendering. Peak fresh-process RSS was 256.2 MiB. The full verification took 11.33 seconds on one pinned CPU with a 2 GiB memory limit and swap disabled. These two pages illustrate the effect of output length on latency. [Per-call measurements](evidence/definition_count_cli/replay.json)

The three modes together occupy 3,949,145 project bytes. Each mode opens only the shared 1,556-byte fit receipt and its own compressed count table. Seven imported project modules add 29,968 bytes. The CLI imports the training script only for the model directory constant, which pulls in the split-data module. Together those two modules account for 8,769 bytes of the deployment. The process used Python 3.10.13, NumPy 2.2.6, Pillow 10.4.0 and the 343,140-byte DejaVu Sans Mono font. Torch was absent. The receipt separately inventories imported third-party files, file-backed memory maps and the font, totalling 106,454,162 unique file bytes on this installation. That measure includes environment startup hooks and shared libraries. [Deployment manifest](evidence/definition_count_cli/replay.json)

To replay the development example, run the following from the repository root with a new output directory. The returned JSON records the input and answer digests and the observed stop. [CLI](../scripts/write_count_definition.py) · [Recorded JSON](evidence/definition_count_cli/dev/ordered/answer.json)

```sh
python -m scripts.write_count_definition references/evidence/definition_count_cli/dev/source.png \
  --mode ordered --out-dir count-answer
```

The pictured source fields credit English Wiktionary contributors via Kaikki/Wiktextract for the morphology (CC BY-SA 4.0) and Princeton WordNet 3.0 for the supplied base gloss. [Source credits](definition_count_data_protocol.md) · [WordNet licence](evidence/definition_count_cli/WORDNET-LICENSE.txt)
