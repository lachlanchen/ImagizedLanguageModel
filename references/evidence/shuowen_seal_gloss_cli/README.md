# Independent CPU replay of the seal dictionary reader

Four fresh processes restored the published reader from eight project files. On the first development JPEG and the first test JPEG, the all-arm JSON matched every archived prediction field, including floating-point scores, and the separate open learned-arm JSON matched the corresponding record. Each HTML card embedded the byte-identical original query JPEG and the exact 48 × 48 canonical bitmap computed from the selected reference. The audit retained the actual stdout and self-contained HTML files. Selection followed source order before looking at either answer. [Exact outputs](outputs.zip) · [Byte counts, addresses, hashes and timings](replay.json)

| First original JPEG | All nine arms, seconds | HTML and open learned arm, seconds | Peak RSS, all / HTML |
| --- | ---: | ---: | ---: |
| Development | 1.980 | 2.109 | 627.57 / 627.60 MiB |
| Test | 1.488 | 2.042 | 627.30 / 627.51 MiB |

Wall time includes Python startup, library imports, reader restoration, inference, serialization and optional HTML. These were fresh processes on one pinned Intel Core i9-14900K CPU with warm filesystem caches. The public single-arm CLI computes the full reader decision before selecting the requested arm. The full deployable project payload is **11,406,848 bytes**, comprising the encoder, reference gallery, dictionary and fit receipt (11,395,731 bytes) plus four Python source files (11,117 bytes). The PyTorch encoder alone occupies 461,520 bytes. The isolated project used the existing CPython 3.10 installation with NumPy 2.2.6, Pillow 10.4.0, Torch 2.11.0 and Safetensors 0.4.3. Their four installed distribution records total 1,212,561,081 bytes. The interpreter, operating-system libraries and additional transitive packages are outside that figure. PyArrow and the publisher archives are needed for this audit only. [Runtime files](replay.json) · [Reader CLI](../../../scripts/read_seal_gloss.py)

Across both complete archives, 1,386 original CODH JPEGs and 11,088 non-null reference-image attachments matched. The 1,386 frequency-arm records each had a null reference. Of the image attachments, 7,420 were original CODH JPEGs and 3,668 were native 64 × 64 PNGs reproduced from the frozen EVOBC atlas. For the two replayed sources, every selected CODH witness was compared with its original ZIP member. All three distinct EVOBC witnesses were additionally recovered from their original publisher ZIP members. The release exposes the native atlas rendering of each EVOBC witness, while the HTML displays the further normalized 48 × 48 reference. The original publisher images reproduced all three native bitmaps using the published preprocessing. The audit used the pinned publisher archive directory, integer member offsets and original CRCs to fetch only the needed members. [Original-image hashes](replay.json) · [EVOBC publisher dataset](https://huggingface.co/datasets/HaisuGuan/EVOBC/tree/c5d67d2bd951f9ae410ef0f1ff42c073e550720f) · [Atlas construction](../../../scripts/etym/build_glyphs.py)

The two embedded original source JPEGs derive from the Kyoto University Institute for Research in Humanities copy of the 1873 Chen Changzhi edition. The National Institute of Japanese Literature collected the CODH Seal Character Dataset, which CODH and the International Institute for Digital Humanities processed under CC BY-SA 4.0. The normalized EVOBC witness images derive from Guan et al., CC BY-NC-SA 4.0. The cards reproduce the reader’s selected Shuowen.org transcription, provided under Apache-2.0. [Seal data, credit and terms](../../shuowen_codh_source_result.md) · [EVOBC source record](https://huggingface.co/datasets/HaisuGuan/EVOBC) · [Digital transcription license](https://github.com/shuowenjiezi/shuowen/blob/6553a350763ce4feca2c5d1cc2cad7e594dc2975/LICENSE)

From the repository root, use any available CPU in place of CPU 4. The destination for the original CLI outputs must be a new ZIP path. [Replay implementation](../../../scripts/replay_seal_gloss_cli.py)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 4 \
  python3 -m scripts.replay_seal_gloss_cli \
  --freeze-sha abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d \
  --fit-sha 7c974229cad6759a582eb3dad821d2d02d2320d5c2519aeab1b61bd41bcae881 \
  --outputs /tmp/seal-gloss-cli-outputs.zip
```
