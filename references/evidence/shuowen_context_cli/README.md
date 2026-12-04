# Reading a seal with its quotation on one CPU

The public CLI reproduced the frozen answers for the first original DEV and TEST sources in all four user-facing modes. Eight fresh processes wrote byte-identical answer PNGs and matched every saved state field, body key, bit cost, transcript and stop. Eight further processes supplied the emitted PNG as a candidate and returned exactly its saved bit cost. Python reproduced both exchanged-quotation states and answer PNGs from the same seal and the next family's masked quotation. Selection used source order alone. The answers below illustrate execution; the replay did not consult either attached definition. [Frozen release](../shuowen_context_reading/freeze.json) · [Replay receipt](receipt.json)

| Input | Ordered | Bag | Image | Context | Exchanged quotation |
|---|---|---|---|---|---|
| DEV 禘 · [seal](dev/source.jpg) · [quote](dev/quote.png) | [蟬也](dev/ordered/answer.png) | [牝也](dev/bag/answer.png) | [祭也](dev/image/answer.png) | [蟬也](dev/context/answer.png) | [相也](dev/exchanged/answer.png) |
| TEST 蔦 · [seal](test/source.jpg) · [quote](test/quote.png) | [艸也](test/ordered/answer.png) | [艸也](test/bag/answer.png) | [艸也](test/image/answer.png) | [絝也](test/context/answer.png) | [艸也](test/exchanged/answer.png) |

Each linked answer has an adjacent `answer.json` with its full conditional state. The receipt identifies each donor by original crop address and quotation digest. The example commands below take the two real image files and score the first answer in a second invocation. [Public CLI](../../../scripts/read_seal_in_context.py) · [Model specification](../../shuowen_context_count_protocol.md)

```sh
example=references/evidence/shuowen_context_cli/dev
python -m scripts.read_seal_in_context "$example/source.jpg" "$example/quote.png" \
  --mode ordered --out-dir /tmp/shuowen-free
python -m scripts.read_seal_in_context "$example/source.jpg" "$example/quote.png" \
  --mode ordered --candidate-png /tmp/shuowen-free/answer.png --out-dir /tmp/shuowen-scored
```

## Deployment and latency

The isolated bundle held 6,646,551 project bytes across 18 files. It included 6,596,105 bytes of model assets, 29,369 bytes of executed project code and 21,077 bytes of font license notices. The reader used the shared seal encoder, FIT radical estimator, glyph painter and fitted quotation counts. The lexical reference gallery and the earlier complete-clause template bank were absent from the bundle. The optical estimator still uses training examples to estimate radical probabilities. The Python interpreter and external packages are additional dependencies. This run used NumPy 2.2.6, Pillow 10.4.0 and Safetensors 0.4.3. Torch was absent from the import trace. The workstation installation supplies Safetensors through the Python user site. [Per-file manifest, package versions and hashes](receipt.json)

| Measure | Observed time |
|---|---:|
| Eight fresh free CLI invocations, including process startup, restoration and file output | 0.576–2.016 s |
| Eight fresh CLI invocations with the self-candidate | 0.374–1.603 s |
| Model restoration inside a separate process after imports | 0.578 s |
| Warm ordered prediction and PNG encoding, DEV / TEST | 6.030 / 4.761 ms |
| Warm context-only prediction and PNG encoding, DEV / TEST | 0.241 / 0.245 ms |

Each warm measurement is the median of five calls following one initial call, with native input bytes already in memory. The receipt includes the individual times and separate warm candidate-scoring times. Peak RSS reached 171.0 MiB across the 16 fresh processes and 172.5 MiB in the warm measurement process. The entire audit ran on one pinned core with zero swap. These timings describe two specific source pairs on a shared workstation. [Reproducer](../../../scripts/replay_shuowen_context_cli.py)

## Source credit

The original JPEGs depict the Chen Changzhi 1873 edition of Xu Shen's *Shuowen Jiezi*, revised by Xu Xuan and colleagues and held at Kyoto University's Institute for Research in Humanities. The Seal Character Dataset credits the National Institute of Japanese Literature for collection and CODH and the International Institute for Digital Humanities for processing. The two JPEGs match the publisher's original members and retain CC BY-SA 4.0. Their complete member paths are in the receipt. The masked quotation strips are modern typesettings of the Shuowen.org transcription, distributed under Apache-2.0, using the Noto/HanaMin painter. [Photo collection and terms](https://codh.rois.ac.jp/tensho/book/TE00039/) · [Source qualification and transcription credit](../../shuowen_codh_source_result.md) · [Quotation preparation](../../shuowen_usage_data.md) · [Font notices](../../../models/seal_gloss_ink/README.md)
