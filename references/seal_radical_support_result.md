# Which Shuowen openings can the radical writer express?

Substituting radicals into training phrases gave positive probability to 73 authentic openings whose complete wording was absent from training. None became the most probable answer. On all 1,386 seal photographs the writer chose an opening already present in FIT. It reproduced 55 recorded openings exactly. Supplying the attested radical increased this count to 78. These are literal results on previously studied headword families. [Registered comparison](seal_radical_writer_protocol.md) · [Frozen answers](evidence/seal_radical_reading/freeze.json) · [Independent receipt](evidence/seal_radical_support/result.json)

| Count | DEV | TEST |
|---|---:|---:|
| Original seal photographs | 679 | 707 |
| Recorded opening occurs verbatim in FIT | 202 | 233 |
| Additional recorded openings reachable by substitution | 40 | 33 |
| Recorded opening outside the writer’s entire support | 437 | 441 |
| Attested radical absent from FIT | 16 | 16 |
| Optical top-one radical equals the attested heading | 398 | 405 |
| Exact opening from the optical radical distribution | 22 | 33 |
| Exact opening with the attested radical supplied | 32 | 46 |
| Exact opening from the 32 weighted neighbours | 13 | 15 |
| Exact opening from the first neighbour | 6 | 4 |
| Exact opening from the FIT opening frequencies | 5 | 5 |

The 5,626 FIT entries contained 4,416 distinct openings and 474 radicals. The substitution rule could express 344,334 further distinct strings. On average those strings together received 3.05% of the predicted probability on DEV and 2.96% on TEST. The attested-radical calculation was defined on 663 DEV and 691 TEST entries. Its distribution supported 214 and 253 recorded openings, respectively, including 20 and 21 absent from FIT. The remaining 16 entries per split have no attested-radical distribution in this bank. [Per-source probabilities, decisions and Xu entry IDs](evidence/seal_radical_support/rows.jsonl.gz)

## Probability of the recorded wording

A finite loss requires positive probability for the entire recorded opening. Across all cases, each method with a defined distribution assigned zero probability to at least one target, giving infinite unrestricted mean loss. The table compares the same cases within each row. The four-way intersection is small because weighted neighbours can vote only for openings among their 32 FIT entries. Lower loss assigns more probability to the recorded wording. [All pairwise intersections and denominators](evidence/seal_radical_support/result.json)

| Methods with positive target probability | Split | Cases | Optical radical, bits/opening | Attested radical | Weighted neighbours | FIT prior |
|---|---|---:|---:|---:|---:|---:|
| All four | DEV | 34 | 5.950 | 4.951 | 4.376 | 9.816 |
| All four | TEST | 41 | 5.769 | 4.364 | 4.415 | 9.762 |
| Optical and attested radical | DEV | 214 | 10.657 | 9.976 | | |
| Optical and attested radical | TEST | 253 | 10.313 | 9.365 | | |
| Optical radical and FIT prior | DEV | 202 | 9.994 | | | 11.054 |
| Optical radical and FIT prior | TEST | 233 | 9.635 | | | 10.912 |

## First newly reachable opening in each split

- **DEV, Xu entry 607, source ordinal 27.** The recorded opening is **艸履也**. The training entry for 鞮 supplies 革履也 under 革. Substituting 艸 gives the recorded wording with probability 0.00000317. The writer chose 艸也 with probability 0.1234. [Source and FIT addresses](evidence/seal_radical_support/rows.jsonl.gz) · [FIT entries](evidence/shuowen_seal_gloss_data/fit.jsonl.gz)
- **TEST, Xu entry 393, source ordinal 20.** The recorded opening for 蔦 is **寄生也**. The training entry for 餬 supplies 寄食也 under 食. Substituting 生 gives the recorded wording with probability 1.04 × 10⁻¹⁰. The attested heading is 艸, under which 寄生也 has zero probability. The optical and attested-radical modes both give 艸也. This case shows how a different radical can make a wording reachable. [Source and FIT addresses](evidence/seal_radical_support/rows.jsonl.gz) · [FIT entries](evidence/shuowen_seal_gloss_data/fit.jsonl.gz)

## Reproduction

The audit authenticated both emission archives, every referenced photograph and PNG, and both original rosters before opening previously sealed edition labels. Each opening and heading was checked against its addressed Xu transcription. For each training radical and template, the audit formed the integer numerator equal to the FIT size times the joint count plus eight times the template count. It added numerators for routes producing identical strings before dividing by the radical-specific denominator. Multiplication by each saved radical probability vector then gave the optical distribution. The independent calculation reproduced every published first-choice string. Its maximum normalization error was below 1.0 × 10⁻¹⁵. The weighted-neighbour calculation used the original saved IDs and weights. [Audit code](../scripts/audit_seal_radical_support.py) · [Collision and tie fixture](../tests/test_seal_radical_support.py)

The measured phase used one CPU core for 6.45 seconds, reached 303,357,952 bytes of cgroup memory and used zero swap. It made no model calls. The source photographs are from the CODH TE00039 edition. The electronic Xu text and radical headings come from the archived Shuowen.org transcription. Accuracy here measures identity with that transcription. [Image credits and edition provenance](shuowen_codh_source_result.md) · [Archived transcription](https://github.com/shuowenjiezi/shuowen/tree/6553a350763ce4feca2c5d1cc2cad7e594dc2975)
