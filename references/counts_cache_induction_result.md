# E14: a learner with no gradient step (result)

**A count memory, a page cache and exact-match induction, mixed with seven weights fitted by EM, beat the count memory alone in both scripts. In Chinese the system reaches 5.86 bits per character in 77 CPU-seconds, below every mixture with a trained transformer measured here. No neural network or gradient step is involved.** A longer history helps Chinese up to about 1,000 characters and does not help cuneiform beyond about 250 symbols.

[Protocol, registered before any code](counts_cache_induction_protocol.md) · evidence: [Chinese](evidence/e14/zh.json), [cuneiform](evidence/e14/cuneiform.json), history length ([Chinese](evidence/e14/zh_history.json), [cuneiform](evidence/e14/cuneiform_history.json)) · code: [`scripts/e14_counts_cache_induction.py`](../scripts/e14_counts_cache_induction.py)

The theorems behind the design are in `Counts.lean` and `Sufficiency.lean`:
* counts merge exactly and do not depend on order (`count_merge`, `count_order_free`);
* they are a sufficient statistic with a closed-form optimum (`counts_sufficient`, `count_mle`);
* a mixture loses at most log(1/w) to its best component, and its weight fit is concave (`mixture_regret`, `mixture_loglik_concave`);
* an equality-only predictor follows a renaming exactly (`induction_rebinds`).

## Main result: the same information as the transformers

Each target is predicted from at most the 63 preceding symbols of its 64-symbol window. Test bits per symbol on 262,144 targets per script:

| | Counts alone | + cache | + induction | **All three** | Gain over counts | Cost |
|---|---:|---:|---:|---:|---|---:|
| Chinese | 6.078 | 5.949 | 5.939 | **5.860** | −0.218 [−0.312, −0.152] | 77 CPU-s |
| Sumerian cuneiform | 3.250 | 3.233 | 3.166 | **3.161** | −0.090 [−0.101, −0.079] | 67 CPU-s |

**Registered decision: exact identity pays at the symbol level in both scripts** (both upper bounds are below 0).

For comparison on the same Chinese test targets:
* the table transformer after one pass (1,141 s on 3 threads): 7.667;
* the best counts-plus-transformer mixture (E11): 5.988.

**By training count (Chinese):**

| Target seen in training | Counts alone | Count system |
|---|---:|---:|
| never | 24.41 | **10.94** |
| 1–9 times | 15.79 | 14.75 |
| 10–99 | 12.11 | 11.36 |
| 100–999 | 9.64 | 9.18 |
| ≥ 1,000 | 5.53 | 5.37 |

On characters never seen in training the count system is the best of any system here, ahead of the pixel transformer (14.73). A character the training text never contained is often repeated within its page, and the cache copies it.

**By match length (Chinese).** The longer the exact match, the larger the gain:

| Longest earlier match of the last symbols | Share of positions | Counts alone | Count system |
|---|---:|---:|---:|
| none | 73.7 % | 6.00 | 5.93 |
| 1 symbol | 18.6 % | 6.45 | 5.97 |
| 2 symbols | 4.4 % | 6.30 | 5.44 |
| 3 symbols | 3.3 % | 5.53 | **4.28** |

**Cost.** The 77 CPU-seconds are 14 for the memory build and 63 for fitting weights on the development stream. The fitting figure includes the three ablation fits and the grid over ε and ρ, so it overstates the cost of the full system alone. Inference on the 262,144 test characters took 0.5 CPU-seconds. The memory is 307 MB for Chinese and 38 MB for cuneiform.

## E14b: history length

Every target now gets the previous L symbols of the stream, and the Kneser–Ney context is the true previous three symbols. Test bits per symbol:

| History L | Chinese | Cuneiform | Inference CPU-s (Chinese) |
|---|---:|---:|---:|
| counts alone | 6.047 | 3.194 | — |
| 64 | 5.679 | 3.055 | 0.3 |
| 256 | 5.544 | **3.045** | 1.2 |
| 1,024 | **5.506** | 3.065 | 5.4 |
| 4,096 | 5.509 | 3.093 | 34.9 |

* **Chinese:** a longer history pays up to about 1,000 characters (4,096 − 64: −0.170 bits [−0.247, −0.105]) and then saturates. The total gain over counts is −0.54 bits [−0.73, −0.38].
* **Cuneiform:** the best history is 256 symbols, and 4,096 is worse than 64 (+0.038 [+0.027, +0.047]). Tablets average about 110 symbols, so a longer history mostly reaches into other tablets, and this induction weighs all matches equally.
* **Registered reading:** a growing page memory pays in Chinese up to the length of a section, not without limit. The cost of searching the history grew linearly with L, as designed.

## E14c: the count memory's learning curve

Count memories built from the first 2¹⁸ to 2²³ training characters, against the table transformer's own checkpoints after the same amounts of text (one pass). Test bits per character, Chinese ([evidence](evidence/e14/zh_learning_curve.json)):

| Training characters | 2¹⁸ | 2¹⁹ | 2²⁰ | 2²¹ | 2²² | 2²³ |
|---|---:|---:|---:|---:|---:|---:|
| Count memory | 8.42 | 7.72 | 7.25 | 6.79 | 6.40 | 6.08 |
| Count memory, build CPU-seconds | 0.24 | 0.57 | 1.17 | 2.84 | 4.91 | 8.74 |
| Table transformer, one pass | 9.84 | 9.85 | 9.48 | 8.96 | 8.52 | 7.67 |

* **Data multiplier at the transformer's one-pass quality: 8×.** The memory built from 2²⁰ characters (7.25 bits) is the smallest one at or below the transformer's 7.67 after 2²³ characters.
* **Compute multiplier at that quality: pending.** The registered figure is in CPU-seconds and needs the ten-pass run's measurement of the transformer's CPU-seconds per update. For orientation only: the transformer's pass took 1,141 s of wall clock on three threads, evaluations included, and the 2²⁰ memory took 1.2 CPU-seconds to build.
* This holds at the quality of a small transformer after one pass. The transformer keeps improving with more passes and the count memory does not, so the ratio falls as the quality level rises.
* The same build measured 13.9 CPU-seconds in E14 and 8.7 here, under different machine load.

Cuneiform count memories reach 3.94 bits from 2¹⁷ symbols and 3.25 from 2²² ([evidence](evidence/e14/cuneiform_learning_curve.json)); the cuneiform transformer is still to run.

## E14d: longest-match induction (null result)

The induction expert was given matches of up to 12 symbols, weights by match-length class, and a recency weight among the longest matches. Test bits per symbol ([Chinese](evidence/e14/zh_longest_match.json), [cuneiform](evidence/e14/cuneiform_longest_match.json)):

| Setting | Chinese: E14d | Chinese: E14 | Cuneiform: E14d | Cuneiform: E14 |
|---|---:|---:|---:|---:|
| Window (the transformers' information) | 5.860 | 5.860 | 3.159 | 3.161 |
| Sliding history of 1,024 | 5.506 | 5.506 | 3.052 | 3.065 |

In the window setting the paired difference is −0.000 [−0.000, +0.000] for Chinese and −0.001 [−0.002, −0.000] for cuneiform. **Registered decision: not adopted**, because the Chinese upper bound is not below 0. Longer matches are sharper (Chinese: 4.83 bits at a 3-symbol match, about 3.5 at 7 or more), but they cover under 2 % of positions in a window, and E14's single weight for matches of three or more symbols already captured nearly all of the gain.

## What this does and does not show

* It shows that the statistics a small transformer spends its first passes on can be had in seconds by counting and copying, in two unrelated scripts.
* It does not show understanding. The system has no model of anything beyond three symbols of local context and exact repetition.
* The compute multiplier against a transformer, registered against the ten-pass Chinese transformer ([E11b](zh_long_transformer_protocol.md)) and the cuneiform transformer ([E13](cuneiform_protocol.md)) and computed by [`scripts/summarize_frontier.py`](../scripts/summarize_frontier.py) ([evidence](evidence/frontier.json)). *Cuneiform (finished 1 December 2026):* the table transformer ends at 3.902 bits per symbol after 7,526 CPU-seconds of training; the count memory built from 262,144 symbols, a sixteenth of the stream, already scores 3.766 in 0.13 CPU-seconds. That is a factor of 58,800 in computation and 16 in text, at the transformer's quality. *Chinese (finished 1 December 2026, [result](zh_long_transformer_result.md)):* after all ten passes (121,392 CPU-seconds) the transformer stands at 6.088 bits per character and has not reached the count memory (6.078 in 13.9 CPU-seconds) or the full count system (5.860 in 76.8), so only lower bounds exist: more than 950 times in the registered wall-clock accounting, more than 8,765 and 1,581 times in CPU-seconds.
* The next registered step, [E15](ilm_u_protocol.md), puts a pixel correction on top of this system.
