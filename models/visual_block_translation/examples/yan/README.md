# Two pictured Chinese sentences containing 言

The author selected these two examples before the preceding translation study. Each run used the original Chinese source PNG and drew its English answer in a fresh CPU process. The table transcribes every emitted cell, including the repeated endings.

| Original source | Optical readback | Drawn cells | Stop |
| --- | --- | ---: | --- |
| [他一言不發，默默離開了會場。](../../../visual_translation_writer/examples/yan/utterance/source.png) | [He seeyen crcscrcccrcccrcccrcccrcccrcecrcanrercre.cr](utterance/answer.png) | 52 | EOS |
| [他直言這個計畫還不成熟。](../../../visual_translation_writer/examples/yan/speaking/source.png) | [He is aesecseairecircccrccnrccnrccnrccnrccnrccnrcccrcccrccnrcocreccr](speaking/answer.png) | 68 | EOS |

Both replies began with an English pronoun and then repeated letter patterns. Neither conveyed the requested complete sentence. The readbacks use the shared English ink table. Where multiple characters share a bitmap, the displayed text uses the sole ASCII reading if one exists. The full records retain all candidates at the 32 ambiguous positions in the first answer and the 38 in the second. These two demonstrations are outside both evaluation cohorts. [Utterance readback](utterance/readback.json) · [Speaking readback](speaking/readback.json)

A second run of each command used an isolated Linux CPU environment with the original source mounted read-only. Five model files occupied 28,535,806 bytes and five project modules occupied 31,269 bytes, in addition to the installed Python environment and system libraries. Both answer PNGs, complete event traces and float32 block arrays matched byte for byte. The model ran without network access or a GPU. [Deployment files and hashes](deployment.json) · [Verification script](../../../../scripts/verify_ordered_translation_bundle.py)

```sh
python -m scripts.write_visual_block_translation \
    --source models/visual_translation_writer/examples/yan/utterance/source.png \
    --output answer.png --trace events.json --blocks predicted.npy
```
