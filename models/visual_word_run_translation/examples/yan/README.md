# Two pictured Mandarin sentences containing 言

The author selected these two sentences before the earlier translation study. The original source PNGs were passed unchanged to the genuine word writer and its matched spelling-feature control. All six replies ended with EOS.

| Original Chinese sentence | Genuine, one pass | Genuine, four passes | Reassigned spelling, four passes |
| --- | --- | --- | --- |
| [他一言不發，默默離開了會場。](../../../visual_translation_writer/examples/yan/utterance/source.png) | [He remained without silent silent silent silent.](utterance/genuine_one.png) | [He remained the silent silent and silent.](utterance/genuine_four.png) | [He was silent silent he the silent.](utterance/permuted_four.png) |
| [他直言這個計畫還不成熟。](../../../visual_translation_writer/examples/yan/speaking/source.png) | [He is pronounce this not not his point.](speaking/genuine_one.png) | [He is pronounce this not not his point.](speaking/genuine_four.png) | [He is behaves the understand the magazine.](speaking/permuted_four.png) |

The replies to the first sentence repeat words associated with silence and omit the departure from the venue. Neither genuine setting changed the second answer, which misses the speaker’s statement that the plan is still immature. These are author-selected examples outside the masked assessments. The readback JSON files preserve visually ambiguous letters and hashes of the input, output and readback table.

| Source | Pass decisions | Optical readbacks |
| --- | --- | --- |
| Utterance | [One](utterance/genuine_one.json) · [Four](utterance/genuine_four.json) · [Reassigned](utterance/permuted_four.json) | [One](utterance/genuine_one_readback.json) · [Four](utterance/genuine_four_readback.json) · [Reassigned](utterance/permuted_four_readback.json) |
| Speaking | [One](speaking/genuine_one.json) · [Four](speaking/genuine_four.json) · [Reassigned](speaking/permuted_four.json) | [One](speaking/genuine_one_readback.json) · [Four](speaking/genuine_four_readback.json) · [Reassigned](speaking/permuted_four_readback.json) |

## Offline CPU deployment

Each of the six calls was repeated in a fresh Linux process with an isolated network namespace, CPU-only device tree, and the corresponding Chinese input mounted read-only. The five model files, including the complete learned weights, ink bank and word prototypes, occupied 41,745,820 bytes for the genuine fit and 41,745,821 bytes for the control. The five inference modules added 33,460 bytes to each deployment. These sizes exclude the installed Python runtime and system libraries. All six native answer images and complete confidence/commit traces matched byte for byte. [File sizes and verification receipt](deployment.json) · [Isolated runner](../../../../scripts/verify_word_run_translation_bundle.py)

```sh
python -m scripts.write_visual_word_run_translation \
    --source models/visual_translation_writer/examples/yan/utterance/source.png \
    --output answer.png --trace decisions.json --passes 4
```
