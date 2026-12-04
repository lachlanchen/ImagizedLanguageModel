# Writing a definition from a printed dictionary headword

The integrated canvas writer and the standalone page writer produced byte-identical answer PNGs for all three printed headwords below. Each original crop was reconstructed from its private PDF. The recovered spellings, base analyses, first WordNet sense addresses and four-row page images matched the earlier optical replay. These were the first previously verified examples from each book. Their generated definitions are ungraded. [Source selection and credits](../../printed_head_cli_replay_result.md) · [Earlier recovered pages](../printed_count_definition/README.md) · [Audit receipt](receipt.json)

| Original printed source | Recovered head and formation | Complete generated answer | Words |
|---|---|---|---:|
| 金正基, *英语词根词典*, PDF p. 25 | container · contain + -er | [someone who is of include or contain](jin-root.png) | 7 |
| 金正基, *英语词缀词典*, PDF p. 58 | affectation · affect + -ation | [the quality of feeling or aspect of or emotion](jin-affix.png) | 9 |
| John Ayto, *Word Origins*, PDF p. 21 | affinity · affine + -ity | [the quality of being affine and affine](ayto.png) | 7 |

All three answers stopped with `length_complete`. A fresh standalone CLI invocation on each previously recovered page matched the integrated writer's predicted length, length probability, word sequence, reveal order and probability at each of the 23 committed positions. Rebuilding each reveal on a blank canvas reproduced all 26 saved PNGs, including the initial blank and final answer for each page. The receipt retains the private source hashes and coordinates. The four PNGs published here are model outputs. [Standalone writer](../../../scripts/write_masked_count_definition.py) · [Verification code](../../../scripts/replay_masked_count_printed.py)

The first canonical head with a missing page, *videodensitometer*, reproduced the earlier abstaining analysis. It returned zero words, an empty trace, no predicted width, and the canonical blank answer image with status `abstain`. [Original head](../full_definition_count_cli/unlisted/first_missing/source.png) · [Returned answer](abstention.png)

To run the integrated writer on a privately supplied cropped headword, use a new output directory. The command saves the recovered page when available, the generated answer and the successive word images. [Integrated CLI](../../../scripts/define_with_canvas.py)

```sh
python -m scripts.define_with_canvas HEADWORD.png --input scan --mode infill --steps --out-dir reading
```

The independent audit took 5.20 seconds on one CPU under a 2 GiB memory limit with swap disabled. The three standalone page CLI calls took 1.47–1.67 seconds each. Those times start after optical page recovery. The base clues come from Princeton WordNet 3.0. [WordNet licence](../printed_count_definition/WORDNET-LICENSE.txt)
