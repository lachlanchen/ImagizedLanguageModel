# Reading printed dictionary headwords on one CPU

All 12 fresh command-line runs reproduced the frozen headword analyses, including the selected rule and its training witness when present. The inputs were the first distinct enrolled crop in publisher order from each of three dictionaries. For each crop, a new rendering from the authenticated private PDF matched the archived grayscale raster and the original PNG bytes. All four modes received the same bytes. [Source coverage](printed_derivative_heads_result.md) · [Frozen predictions](evidence/printed_head_reading/freeze.json)

| Dictionary | PDF page | Crop (pixels) | Printed head recovered in all modes | Greedy, beam and pooled outputs | Literal output |
|---|---:|---:|---|---|---|
| Jin, root dictionary | 25 | 193 × 24 | container | contain + -er | contain + -er |
| Jin, affix dictionary | 58 | 204 × 29 | affectation | affect + -ation | affect + -ation |
| Ayto, *Word Origins* | 21 | 95 × 29 | affinity | affine + -ity | Base and affix both absent |

The replay checked each returned field image against its canonical rendering, the head image against its frozen digest, and the optical frame weights and candidate decisions against the release. The archive contains nine distinct model-produced strips. Source scans stay with the private editions. These three cases test reproducibility. The larger assessment measures morphological accuracy. [Produced strips](evidence/printed_head_cli_replay/strips.zip) · [Independent assessment](printed_head_assessment_result.md)

### Runtime and footprint

| Public mode | Fresh CLI wall time, range over 3 books | Warm median per image, 9 calls | Largest fresh process RSS |
|---|---:|---:|---:|
| Greedy | 2.040–2.372 s | 3.85 ms | 756.5 MiB |
| Beam | 2.152–2.388 s | 18.54 ms | 756.2 MiB |
| Pooled | 2.034–2.210 s | 18.60 ms | 755.9 MiB |
| Literal | 1.970–2.045 s | 3.85 ms | 756.6 MiB |

Fresh timings include interpreter startup, model restoration, reading the input and writing the JSON and PNG files, with a warm filesystem cache. Warm timings begin with an already loaded reader and PNG bytes in memory and end when the output images and trace are ready. Reader restoration after imports took 0.228 s. The complete verified replay took 31.36 s on one pinned CPU under a 2 GiB memory limit with swap disabled. [Per-call timings and file hashes](evidence/printed_head_cli_replay/replay.json)

The isolated project directory contained **13,964,997 bytes** across 42 files. This included 403,061 bytes of Python source, the trained optical weights (793,660 bytes), morphological rules (1,990,889 bytes), their fit receipt (1,787 bytes) and the WordNet archive used for spelling lookup (10,775,600 bytes). The interpreter, installed libraries and system font are additional dependencies. The replay used Python 3.10.13, CPU inference with PyTorch 2.11.0+cu130, OpenCV 4.11.0, NumPy 2.2.6, Pillow 10.4.0, safetensors 0.4.3 and the 343,140-byte DejaVu Sans Mono font. The normal entry point also imports the project's visual language package. PDF reconstruction uses PyMuPDF in the verification process. [Deployment manifest](evidence/printed_head_cli_replay/replay.json) · [Reproducer](../scripts/replay_printed_head_cli.py)

To reproduce a single analysis from a locally available, tightly cropped headword, use a new output directory. The command writes readable head, base and affix strips for the fields it recovers.

```sh
python -m scripts.define_from_scan HEAD.png --mode greedy --analysis-only --out-dir reading
```
