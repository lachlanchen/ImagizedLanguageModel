# Replaying the counted definition writers from native pages

Both canvas modes reproduced the frozen answer PNG, words, predicted length and every slot choice and probability on all 48 four-row inputs. The original autoregressive writer and its sparse implementation each reproduced all 48 autoregressive answers and stops. Eight fresh CLI processes also reproduced the complete outputs for the first enrolled DEV and TEST requests. The audit used the original source images and frozen outputs. It used no publisher definitions or meaning grades. [Replay receipt](replay.json) · [Frozen outputs](../masked_count_definition/freeze.json) · [Reproducer](../../../scripts/replay_masked_count_cli.py)

| Check | DEV (24 pages) | TEST (24 pages) |
|---|---:|---:|
| Both canvas modes completed the same predicted width | 24 | 24 |
| Adaptive fill chose a position out of left-to-right order | 16 | 19 |
| Adaptive and left-to-right fill produced different answer PNGs | 8 | 9 |
| Autoregressive writer chose EOS | 21 | 23 |
| Autoregressive writer reached the 48-word cap | 3 | 1 |

The fitted length counts independently recovered every canvas width, ranging from 2 to 13 words. Both modes filled every slot exactly once, and every selected native word matched the recorded position in the final image. The terminal status `length_complete` records that the predicted number of slots was filled. [Fit and length rule](../../masked_count_definition_protocol.md)

On the first DEV input, *corticorelin*, both canvas modes wrote “a corticotropin manner that stimulates”. On the first TEST input, *primpy*, adaptive fill wrote “abounding in groom with primp” and left-to-right fill wrote “having the quality of primp”. The autoregressive output on that page was “the act of primp” followed by EOS. [DEV page](dev/source.png) · [DEV output](dev/infill/answer.png) · [TEST page](test/source.png) · [Adaptive output](test/infill/answer.png) · [Left-to-right output](test/left/answer.png) · [Autoregressive output](test/autoregressive/answer.png)

| Runtime | Project bytes | Cold CLI, DEV / TEST (s) | Warm prediction, DEV / TEST (ms) | Peak fresh CLI RSS (MiB) |
|---|---:|---:|---:|---:|
| Adaptive canvas | 2,637,938 | 1.674 / 1.525 | 6.53 / 6.58 | 427.4 |
| Left-to-right canvas | 2,637,938 | 2.025 / 1.425 | 7.38 / 8.58 | 427.2 |
| Original dense autoregressive | 1,717,545 | 0.979 / 0.960 | 55.61 / 17.82 | 316.0 |
| Sparse autoregressive used for the release | 1,723,011 | 1.061 / 0.997 | 4.87 / 4.37 | 318.4 |

Each cold time includes interpreter startup, model restore, prediction and file output on the existing filesystem cache. Warm times are the medians of three repeated in-process calls from source PNG bytes to answer PNG bytes. Each isolated deployment contained only the observed project code and model files. Both canvas modes use the same seven files, including a 2,611,113-byte compressed count table. The project byte counts exclude the Python environment, NumPy, Pillow and the system DejaVu Sans Mono font. The receipt lists imported packages and per-file sizes and hashes. The audit took 27.0 seconds on one pinned CPU with a 2 GiB memory limit, 438.1 MiB peak cgroup memory and zero swap. [Deployment ledger and measurements](replay.json)

To reproduce the first TEST example from the repository root, run each command with a new output directory.

```sh
python -m scripts.write_masked_count_definition references/evidence/masked_count_definition_cli/test/source.png --mode infill --out-dir primpy-infill
python -m scripts.write_masked_count_definition references/evidence/masked_count_definition_cli/test/source.png --mode left --out-dir primpy-left
```

The inputs use English Wiktionary morphology distributed through Kaikki/Wiktextract and the first base-word sense from Princeton WordNet 3.0. [Source credits and selection](../../masked_count_definition_data_protocol.md) · [WordNet licence](WORDNET-LICENSE.txt)
