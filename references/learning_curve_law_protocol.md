# E22: does a power law predict the count memory's learning curve? (registered protocol)

Registered 30 November 2026, from numbers already frozen in [E14c](counts_cache_induction_result.md). No larger memory had been built.

## Question

How much text does a given quality cost? If the test loss of a learner follows

    L(n) = h + A · n^(−γ)

then the answer for any quality is a formula, the ratio of two learners' data needs is a formula (`Efficiency.lean`), and the limit *h* is an estimate of what no amount of text of this kind will beat with this learner.

## Prediction, fixed now

Least squares on the six registered points of the Chinese count memory (2¹⁸ to 2²³ training characters; 8.416, 7.722, 7.248, 6.786, 6.404, 6.078 bits) gives

    h = 4.447 bits,  A = 3.953 bits at 2¹⁸,  γ = 0.254   (root-mean-square error 0.020 bits)

| Training characters | 2²⁴ | 2²⁵ | 2²⁶ | 2²⁷ |
|---|---:|---:|---:|---:|
| **Predicted bits per character** | 5.821 | 5.599 | 5.413 | 5.257 |

Fitting the first five points alone predicts the sixth as 6.110 against the measured 6.078.

## Measurement

* **Text:** the same pinned Chinese Wikipedia shard and the same article order as E4, continued past the first 2²³ training characters; test and development articles stay excluded by the same hash rule.
* **Learner:** the modified Kneser–Ney count memory of E14, unpruned, over the same 22,298 characters.
* **Test:** the same 262,144 targets and windows as E14 (counts alone).
* Sizes 2²⁴, 2²⁵, 2²⁶, 2²⁷, each built from a prefix of one stream. Build CPU-seconds and table bytes are recorded.

## Decision

* **The law extrapolates** if all four measured values lie within 0.10 bits of the predictions.
* **It bends** otherwise: report the signed errors and the refit, and say in which direction (faster or slower than predicted).
* If memory does not allow an unpruned table at 2²⁷, the test stops at the largest size that fits and says so; pruning is not substituted.

## Secondary, reported without a threshold

The full count system (memory, cache and induction, weights refitted on the development stream) at the largest size.

## Resources

CPU only, at most 2 threads, 9 GB of memory, 45 minutes. Run after the queued jobs release the cores.
