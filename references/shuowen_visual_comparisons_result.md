# Reading an offered definition and predicting a new glyph

The same photograph can be useful for selecting a supplied definition even when the reader cannot write that definition unaided. Two changes to the target distribution isolate the distinction. The first replaces a probability over whole clauses with one over successive glyph positions. The second learns an image distribution for a glyph with no observations at that position.

## Choosing between two supplied openings

The [retrospective comparison](shuowen_open_choice_replay_protocol.md) uses the original 692 disjoint photograph pairs, before any filtering by support. Both Chinese openings are **given**. The reader compares the sum of two negative log probabilities for the original assignment and the exchange. A tie within 10⁻¹⁰ bits earns half a point. The prior without an image ties on every pair. Both learned methods use the same estimated radical distributions. The earlier method pools whole rendered clauses. The second scores the glyphs of each supplied body by position, with a shared length law and a fixed final 也. Neither receives a quotation here.

| Split | Pairs | Whole clause, correct / tied / wrong | Glyphs, correct / tied / wrong | Gain in points per 100 pairs, 95% interval |
|---|---:|---:|---:|---:|
| Development | 339 | 40 / 295 / 4 | 272 / 5 / 62 | 25.7 [21.2, 29.9] |
| Test | 353 | 41 / 307 / 5 | 280 / 7 / 66 | 25.2 [21.0, 29.3] |

Among the 602 previous ties, 472 became correct, 118 wrong and 12 remained tied. Retaining old ties matters. The new law lost six of the 81 earlier correct assignments. It was correct on just 5 of the 12 pairs sharing a radical. The cohorts were already known. The intervals resample whole pairs within a split 10,000 times. They describe this comparison on these examples. [All transitions and subsets](evidence/shuowen_open_choice/result.json) · [Pair ledger](evidence/shuowen_open_choice/pairs.jsonl.gz)

The first correct and first wrong assignments in source order reproduce through four independent command-line processes, including all four log probabilities per pair. Development examples are [瞼 and 夨](evidence/shuowen_open_choice/examples/dev/correct/assignment.json) and [莖 and 𣛹](evidence/shuowen_open_choice/examples/dev/incorrect/assignment.json). Test examples are [枵 and 鋞](evidence/shuowen_open_choice/examples/test/correct/assignment.json) and [㹃 and 藏](evidence/shuowen_open_choice/examples/test/incorrect/assignment.json).

```sh
d=references/evidence/shuowen_open_choice/examples/dev/correct
python3 -m scripts.match_seal_openings "$d/seal1.jpg" "$d/seal2.jpg" \
  --opening "$d/opening1.png" --opening "$d/opening2.png"
```

## Coding an unfamiliar drawing

In the separate [quotation study](shuowen_context_assessment_result.md), a body glyph absent at its predicted position cost 8,202 bits. Ten bits select the escape route and 8,192 describe the 32 × 32 gray levels. A [residual predictor](shuowen_physical_escape_protocol.md) now uses the first pixel and local changes in ink. It assigns positive mass even when there is no dictionary code. The table gives ideal negative log probabilities. File sizes depend on the container and coder.

| Paired quotation input | Families | Body positions | Positions using only the escape | Bits per such position, before → after | Total bits saved per family, 95% interval |
|---|---:|---:|---:|---:|---:|
| Development | 40 | 77 | 20 | 8,202 → 2,709 | 2,747 [1,709, 3,849] |
| Test | 41 | 74 | 16 | 8,202 → 2,626 | 2,176 [1,234, 3,209] |

Across both splits, 24 positions had no corresponding training tile and 12 had a tile seen at another position. Scores for the other 115 positions agreed at the recorded precision. A cost specific to the target drawing adds equally to both assignments. None of 200 paired decisions changed across five input conditions. All 405 freely written answers retained their PNG bytes, spelling and stop. The two earlier masked model readers' judgments transfer to identical items only. Both had credited zero complete answers from the ordered reader on 16 development and 16 test cases each. No new reading was commissioned. [Scalar scoring](evidence/shuowen_physical_escape_score/result.json) · [Identity and grading checks](evidence/shuowen_physical_transfer/result.json)

The first literal pixel bounds the probability of every image by 1/256. After weighting this branch by 1/1,024, even the best unseen image cannot be the most likely next glyph. A system that must emit a particular unencoded form needs another route such as an address into the source image. [Proof and limitations](shuowen_pixel_fit_audit.md)

The [added state](../models/shuowen_physical_escape/fit.json) takes 160,462 bytes plus a 2,224-byte receipt. Fitting took 1.55 s on one CPU core. Starting from the stored visual and quotation states, the [free-output pass](evidence/shuowen_physical_escape/cost.json) took 2.88 s including 1.74 s to restore the model. The scalar comparison took 7.49 s with a one-core quota and zero swap. The stored scope excludes the original optical fit. Run `python3 -m scripts.read_seal_physical --help` for input formats.

## Provenance

The photographed examples retain the publisher's JPEG bytes. Xu Shen, revised by Xu Xuan and colleagues, *Shuowen jiezi*, Chen Changzhi edition (1873), Institute for Research in Humanities, Kyoto University. Seal Character Dataset, National Institute of Japanese Literature, CODH and the International Institute for Digital Humanities, [DOI 10.20676/00000390](https://doi.org/10.20676/00000390), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The digital transcription comes from Shuowen.org under Apache-2.0. [Source addresses and rights](shuowen_codh_source_result.md)

The original fitted state, answer freeze and pair ledger were preserved before the final score join. Their declared contents, source digests and the training receipt were checked on recovery. The [separate recount](../scripts/verify_shuowen_visual_comparisons.py) reads the original and new matrices, reproduces both sets of paired intervals and checks the 256 previously assigned grades, including the archived fixed comparator. [Recount and fresh CLI replies](evidence/shuowen_visual_comparisons.json)
