# Matching two supplied Shuowen definitions to two seal photographs

With both clauses supplied, the radical model assigned them to the correct photographs more often than it exchanged them. The registered lower confidence bound exceeded 50% in each split. The model tied on 602 of 692 pairs. This test measures assignment between supplied texts. Free writing has a separate evaluation. [Registration](../../seal_radical_choice_protocol.md) · [Original result](../seal_radical_choice/result.json) · [Independent replay](receipt.json)

| Source-first pairs | Correct | Tied | Wrong | Score with half credit for ties | Pair-bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|
| DEV | 40 | 295 | 4 | 55.31% | 53.54–57.23% |
| TEST | 41 | 307 | 5 | 55.10% | 53.26–56.94% |

The nearest-answer and global-frequency controls tied on every pair. The 32-neighbor control tied on every DEV pair and gave two correct assignments and 351 ties on TEST. Among the original pairs for which both attached openings had positive probability, the radical model assigned 40/44 correctly on DEV and 41/46 on TEST. Restricting sources to supported openings *before* pairing gave different comparisons. DEV then had 95 correct, one tie and 25 wrong in 121 pairs. TEST had 111 correct, one tie and 21 wrong in 133 pairs. [All strata and controls](receipt.json)

The replay joined 1,386 frozen radical distributions to public assessment rows by crop ID, split, family and JPEG digest. It evaluated each complete wording with the full writer distribution. For each pair, it compared the product of the two attached-clause probabilities against the product after exchanging clauses. It independently reconstructed the neighbor distribution from FIT row IDs and weights, and the prior from FIT wording counts. All 946 pair records across the two pairing schemes matched the original selection, decision and stratum labels. The largest absolute difference across recorded numeric pair fields was 2.23 × 10⁻¹⁶ or less. All 10,000-draw paired bootstrap intervals reproduced. The audit took 8.49 seconds on one pinned CPU with a 528 MiB cgroup peak and swap disabled. [Replay code](../../../scripts/replay_seal_radical_choices.py) · [Native predictions](../seal_radical_reading/freeze.json) · [Public attachments](../seal_radical_assessment/exact.jsonl.gz)

## Four original pairs through the public CLI

Each example is the first supported pair in the split’s full registered order with the specified outcome. All eight input files matched their original publisher ZIP members byte for byte. The fraction below is the probability of the attached assignment divided by the sum of the two assignment probabilities. Each request gives the complete public CLI command, the two clause arguments in order, the source JPEG hashes, the original archive member names and the Xu entry identifiers.

| Split and outcome | Catalogued heads, in image order | Attached openings, in order | Attached assignment fraction | Command and original output |
|---|---|---|---:|---|
| DEV correct | 慲, 屯 | 忘也, 難也 | 0.898052 | [Request](dev/first_supported_correct/request.json) · [CLI output](dev/first_supported_correct/stdout.json) |
| DEV wrong | 醉, 饒 | 卒也, 飽也 | 0.490966 | [Request](dev/first_supported_wrong/request.json) · [CLI output](dev/first_supported_wrong/stdout.json) |
| TEST correct | 枵, 鋞 | 木根也, 温器也 | 0.999969 | [Request](test/first_supported_correct/request.json) · [CLI output](test/first_supported_correct/stdout.json) |
| TEST wrong | 忞, 妯 | 彊也, 動也 | 0.015961 | [Request](test/first_supported_wrong/request.json) · [CLI output](test/first_supported_wrong/stdout.json) |

From the repository root, these commands extract the original JPEGs from the public native archive, verify their hashes and invoke the public CLI in a fresh process. [DEV JPEG archive](../seal_radical_reading/dev.pixels.zip) · [TEST JPEG archive](../seal_radical_reading/test.pixels.zip) · [Public CLI](../../../scripts/choose_seal_meaning.py)

```sh
python -m scripts.replay_seal_radical_choices --example dev/first_supported_correct
python -m scripts.replay_seal_radical_choices --example dev/first_supported_wrong
python -m scripts.replay_seal_radical_choices --example test/first_supported_correct
python -m scripts.replay_seal_radical_choices --example test/first_supported_wrong
```

The crops depict the 1873 Chen Changzhi edition of Xu Shen’s *Shuowen Jiezi*, revised by Xu Xuan and colleagues, held at Kyoto University’s Institute for Research in Humanities. The Seal Character Dataset credits the National Institute of Japanese Literature for collection, and CODH and the International Institute for Digital Humanities for processing. Its JPEGs carry CC BY-SA 4.0. The supplied clauses come from the Shuowen.org digital transcription distributed under Apache-2.0. [Publisher and original archive](https://codh.rois.ac.jp/tensho/book/TE00039/) · [Dataset DOI](https://doi.org/10.20676/00000390) · [Transcription and source qualification](../../shuowen_codh_source_result.md)
