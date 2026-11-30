# E4: a Chinese lexicon read from pixels (result)

**After one pass over 8.4 million characters, no lexicon built from shape beats a plain table overall. Shape wins by a wide margin on characters the training text never showed and loses on the frequent ones. Adding a table to the pixel reader recovers nearly all of the table's quality and keeps most of the gain on unseen characters.**

[Protocol, registered before any training](ilm_etymology_protocol.md) · evidence: [`summary.json`](evidence/e4_zh/summary.json), per-arm results `T.json`, `G.json`, `GT.json`, `E.json` in [`evidence/e4_zh/`](evidence/e4_zh/) · code: [`scripts/train_zh_glyph.py`](../scripts/train_zh_glyph.py), [`scripts/summarize_e4.py`](../scripts/summarize_e4.py)

## Arms

All four share one causal transformer (width 128, 4 layers, context 64) and an exact softmax over 22,298 characters. Only the lexicon differs.

| Arm | Lexicon | Lexicon parameters | Training time (3 threads) |
|---|---|---:|---:|
| T | one learned vector per character | 1,270,908 | 1,141 s |
| G | a small CNN reading the 32×32 printed cell | 71,089 | 6,535 s |
| GT | G plus a table residual | 1,341,868 | 11,002 s |
| E | symbolic etymology: radical and component codes | 602,301 | 3,867 s |

## Test bits per character (262,144 targets)

| Target seen in training | Targets | T | G | GT | E |
|---|---:|---:|---:|---:|---:|
| **all** | 262,144 | **7.667** | 8.985 | 7.764 | 8.790 |
| never | 264 | 34.49 | **14.73** | 16.24 | 22.07 |
| 1–9 times | 584 | 21.94 | **18.08** | 25.82 | 19.09 |
| 10–99 | 4,150 | **16.38** | 17.71 | 17.30 | 16.82 |
| 100–999 | 25,455 | **12.19** | 15.98 | 12.31 | 14.23 |
| ≥ 1,000 | 231,691 | **6.95** | 8.03 | 7.04 | 8.01 |

## Paired differences (article bootstrap)

| Contrast | All targets | Never seen | Seen 1–9 times |
|---|---|---|---|
| G − T | +1.318 [+1.229, +1.397] | −19.76 [−21.77, −19.24] | −3.85 [−5.08, −2.43] |
| GT − T | +0.097 [+0.060, +0.118] | −18.25 [−22.56, −17.04] | +3.88 [+3.52, +4.20] |
| E − T | +1.122 [+1.040, +1.181] | −12.42 [−19.31, −10.74] | −2.85 [−4.60, −0.76] |
| G − E | +0.196 [+0.118, +0.291] | −7.33 [−8.73, −1.79] | −1.01 [−1.71, −0.28] |

## Registered decisions

* **Pixel lexicon success: no.** G is worse than T overall, and the data multiplier at T's quality is below 1 at every checkpoint.
* **Etymology from pixels: no.** Pixels are not better than symbolic component codes overall (G − E is +0.20), though they are better on unseen and rare characters.
* **Abandon component transfer: no.** Both shape lexicons are far ahead of the table where the table has no evidence.

## Reading

* A table learns each frequent character's own vector quickly; a shape reader has to share its few parameters across all 22,298 characters and learns the frequent ones more slowly. In one pass the frequent characters dominate the average.
* On characters with no training evidence the table can only guess, at 34 bits. Shape gives 15 bits: a 20-bit gain from the form alone.
* The hybrid GT keeps the table's quality on frequent characters (+0.09 bits) and the shape gain on unseen ones, but is the worst arm on characters seen 1–9 times, where its table residual is poorly trained and overrides the shape reading. That is a specific fault with a specific fix (shrink the residual by evidence), not a general result against hybrids.
* The count system of [E14](counts_cache_induction_result.md) reaches 5.86 bits on the same targets in 77 CPU-seconds. Shape is therefore not the route to overall quality at this scale; its value is on what the text has not shown.
