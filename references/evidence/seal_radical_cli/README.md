# Replaying the seal opening writer from an original JPEG

Eight fresh CPU processes reproduced every published CLI field and every answer PNG on the first source in each split. Each input JPEG matched the original CODH archive byte for byte. For both sources, a restored reader also reproduced all 474 radical probabilities, the 32 ordered FIT neighbours and the complete records and images for all four arms. All eight answers reached the writer's `complete` stop. The audit used the frozen predictions and source images. It measured no new meaning grades. [Native release](../seal_radical_reading/freeze.json) · [Replay receipt](replay.json)

| First source in release order | Radical writer | Direct neighbour vote | Nearest | FIT prior | Warm time for all four |
|---|---|---|---|---|---:|
| DEV, CODH U+79A7 | [祀也](dev/radical/answer.png) | [除服祭也](dev/direct/answer.png) | [除服祭也](dev/nearest/answer.png) | [艸也](dev/prior/answer.png) | 8.92 ms |
| TEST, CODH U+797F | [艸也](test/radical/answer.png) | [度也](test/direct/answer.png) | [度也](test/nearest/answer.png) | [艸也](test/prior/answer.png) | 6.89 ms |

The eight fresh CLI calls took **1.115–2.133 seconds** from interpreter launch to exit, including restore, JPEG input, inference and both output files. Peak process RSS ranged from 232,312 to 232,620 KiB (226.9–227.2 MiB). Warm times in the table are medians of five calls after one untimed call for each image. They start from JPEG bytes in memory and include rendering all four answers. The command computes the four arms together, then writes the requested arm. One instrumented restore after imports took 1.013 seconds. [Per-call timings and output digests](replay.json)

The isolated deployment opened **6,214,651 project bytes in 17 files**, including the shared convolutional encoder, FIT radical estimator, clause writer and glyph tiles. The complete bundle adds two font licence files, bringing it to 6,235,728 bytes. Python, NumPy, Pillow and safetensors were provided by the installed environment. Torch remained unloaded. Each hash and file size is in the receipt. [Verification code](../../../scripts/replay_seal_radical_cli.py) · [Optical model](../../../models/seal_radical_eye/README.md) · [Glyph bank and licences](../../../models/seal_gloss_ink/README.md)

Run the command from the repository root with a cropped seal image and a new output directory. The four arm names are `radical`, `direct`, `nearest` and `prior`. Each example in the table has an adjacent `answer.json` with its source digest, top five predicted radicals, stop and arm-specific fields. The source images are from the CODH Tensho release of the 1873 Chen Changzhi edition of *Shuowen Jiezi* held by Kyoto University. [Public command](../../../scripts/write_seal_radical.py) · [Original source and credits](../../shuowen_codh_source_protocol.md)

```sh
python -m scripts.write_seal_radical crop.jpg --arm radical --out-dir reading
```
