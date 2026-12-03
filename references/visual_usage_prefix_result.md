# Where the Chinese usage writer leaves the attached English definition

The writer departed from the dictionary wording within eight glyphs on all 408 development examples. On 264 examples its first glyph already differed. Every first error was a competing visible glyph. All reference glyphs belonged to the output vocabulary. At the first disagreement the winning glyph was a median 1.988 nats ahead of the reference, corresponding to about 7.3 times its probability. The archived output and a fresh score at the correct prefix agreed on the first divergence in all 408 cases with the usage and all 408 with the head alone. [Protocol](visual_usage_prefix_protocol.md) · [Numerical result](evidence/visual_usage_prefix/result.json)

| Measurement | Head and usage | Head alone |
| --- | ---: | ---: |
| Diverged on the first glyph | 264/408 | 264/408 |
| Matched the first complete word | 134/408 | 134/408 |
| Matched the complete attached definition and EOS | 0/408 | 0/408 |
| Highest-scoring reference glyph or EOS at its correct prefix | 5,372/13,068 | 5,410/13,068 |
| Chose EOS given all reference glyphs | 249/408 | 228/408 |
| Median winner advantage at first disagreement, nats | 1.988 | 2.011 |
| Median winner advantage on the first glyph, nats | 1.789 | 1.775 |
| Median winner advantage when terminal EOS lost, nats | 0.859 | 0.711 |

The calibrated score selected the attached definition for 232 examples. Even within these correct choices, the free writer diverged on the first glyph for 159 and matched the first complete word for 68. A descriptive readback of all 134 conditioned first-word matches found a single word, *to*. In 114 of the 408 examples the writer matched exactly three initial tiles. The longest matching prefix was seven. The preference between two offered definitions measures their relative scores. Reproducing the attached sequence greedily requires its next event to lead at every prefix, including the end. The existing Lean results give the strict-margin sufficient condition and the weak-margin necessary condition. [Paired-choice assessment](evidence/visual_usage_assessment/score.json) · [Greedy path results in Free.lean](../formal/ilm_theory/IlmTheory/Free.lean)

At the correct prefix where conditioned writing first failed, showing the usage changed the top glyph in 57/408 examples. The head alone selected the reference glyph at five of those failure positions. Showing the usage increased the reference log probability at 199 failures and decreased it at 209. It narrowed the winner's lead at 185 and widened it at 223. Comparing the actual PNGs, the usage extended the matching prefix on eight examples, preserved its length on 395 and shortened it on five. These measurements explain departure from one attached wording. A different wording can express the same sense, which requires a separate semantic assessment.

The one-CPU run verified all 26 production bindings, the two frozen output files and the independent attachment ledger before teacher forcing. It took 7.54 seconds and reached 762,404 KiB peak RSS. An independent decoder rechecked all 1,239 distinct PNGs and reproduced both arms' 816 first-error positions and first-word decisions. All 816 single-example mean log probabilities agreed with the frozen candidate scores to within 0.000000779 nat per event. No archived divergence required the numerical-tie fallback. The per-example ledger contains the reference and winning event, reference log probability and gap at every correct prefix, including EOS. [Per-example ledger](evidence/visual_usage_prefix/prefixes.jsonl.gz) · [Replay code](../scripts/diagnose_visual_usage_prefix.py) · [Original freeze](evidence/visual_usage_writer/freeze.json)
