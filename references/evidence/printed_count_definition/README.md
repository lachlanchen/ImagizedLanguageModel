# Write a definition from a cropped printed headword

Supply a tightly cropped image of one printed English headword and choose a new output directory.

```sh
python -m scripts.define_from_scan_count HEADWORD.png --out-dir reading
```

The command reads the spelling, selects a base and signed affix, and looks up the first indexed WordNet sense of the base. It passes the resulting four-field page to the full ordered count writer with sparse decoding. The output includes the canonical `head.png`, the recovered `page.png` when available, and the actual `answer.png`. The accompanying `answer.json` records the analysis, WordNet address, image digests, answer text, word count and stop. A missing or incomplete page yields a canonical empty answer and an explicit abstention. [Public command](../../../scripts/define_from_scan_count.py) · [Full writer](../../../models/full_definition_count/README.md)

### Three original dictionary crops

| Printed headword | Recovered base and affix | Complete generated answer | Stop |
|---|---|---|---|
| Jin root dictionary, p. 25 · [container](jin-root/head.png) | [contain + -er](jin-root/page.png) | [include person who is have first to observe something](jin-root/answer.png) | EOS, 9 words |
| Jin affix dictionary, p. 58 · [affectation](jin-affix/head.png) | [affect + -ation](jin-affix/page.png) | [the conscious subjective aspect of feeling or emotion](jin-affix/answer.png) | EOS, 8 words |
| Ayto, *Word Origins*, p. 21 · [affinity](ayto/head.png) | [affine + -ity](ayto/page.png) | [the quality of being affine](ayto/answer.png) | EOS, 5 words |

These are the same first-per-book specimens as the earlier optical replay. Each private crop reproduced from its original PDF. Before dictionary access, a live analysis-only call verified that its proposed base matched a previously opened base in the printed-page ledger. All three qualified. Each public head image is a fresh rendering of the recovered spelling; the printed source pixels remain private. This is a deployment check. No held derivative definitions or semantic votes entered it. [Source selection and editions](../../printed_head_cli_replay_result.md) · [Base-lookup ledger](../printed_head_pages/README.md)

For every case, the combined command reproduced the head and page bytes from `scripts.define_from_scan --mode greedy`, including the same base-sense address. It then reproduced the complete answer image, text, word count and stop from `scripts.define_counted_word` on that page. Two fixtures cover an abstained optical analysis and a returned page with a blank base-gloss field. [Replay and original hashes](replay.json) · [Verification code](../../../scripts/verify_printed_count_definition.py) · [Fixtures](../../../tests/test_define_from_scan_count.py)

| Specimen | Fresh CLI, including both restores and all writes | Warm median, 3 calls | Fresh peak RSS |
|---|---:|---:|---:|
| container | 3.391 s | 17.05 ms | 947.4 MiB |
| affectation | 7.347 s | 11.85 ms | 946.9 MiB |
| affinity | 3.344 s | 9.12 ms | 947.1 MiB |

Each cold measurement used a fresh interpreter with a warm filesystem cache. Warm measurements ran from original input bytes through generated PNGs in memory after one call on the same crop, allowing the base-sense cache to serve repeated lookups. The 51 observed project files totalled 15,644,231 bytes, including the optical weights, morphology rules, WordNet archive and full count table. The installed Python stack, including PyTorch, OpenCV, NumPy, Pillow and safetensors, and the system font are additional dependencies. The complete private-source replay took 35.95 seconds on one pinned CPU with a 2 GiB memory limit and swap disabled. [Measurements and file manifest](replay.json) · [WordNet licence](WORDNET-LICENSE.txt)
