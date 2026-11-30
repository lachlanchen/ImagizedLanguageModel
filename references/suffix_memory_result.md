# E31: copying from the training text at every length, at scale (result)

**The lead holds at scale. Both registered predictions are met. With a suffix array of the training text, the system scores 5.067 bits per character at 2²⁶ training characters against 5.270 for the E14 count system, a gain of 0.203 bits [0.082, 0.335]. The gain grew at every doubling: 0.099, 0.143, 0.173, 0.203 bits at 2²³, 2²⁴, 2²⁵, 2²⁶. No gradient step is taken anywhere.**

[Protocol](suffix_memory_protocol.md) · [frozen result](evidence/e31_suffix_memory/result.json) · code `ilm/suffix_memory.py`, `scripts/e31_suffix_memory.py`, test `tests/test_suffix_memory.py`

## Registered endpoints

| training characters | E14 count system | with suffix memory | gain (bits) | targets with a match ≥ 4 | suffix array: CPU-s, size | peak memory |
|---|---|---|---|---|---|---|
| 2²³ (8.4 M) | 5.860 | 5.761 | 0.099 [0.028, 0.179] | 35.7% | 7.8, 64 MB | 1.7 GB |
| 2²⁴ (16.8 M) | 5.597 | 5.455 | 0.143 [0.045, 0.253] | 42.4% | 20.2, 128 MB | 2.5 GB |
| 2²⁵ (33.6 M) | 5.384 | 5.211 | 0.173 [0.066, 0.293] | 48.4% | 46.7, 256 MB | 3.9 GB |
| 2²⁶ (67.1 M) | 5.270 | **5.067** | **0.203** [0.082, 0.335] | 53.6% | 106.6, 512 MB | 6.4 GB |

Intervals are 95% article-bootstrap intervals of the paired difference on the 262,144 test targets.

Check against E29 at 2²³: the suffix array (every length 4–24) and E29's six hash tables differ by 0.0003 bits. The new structure reproduces the old result and then goes where the tables could not.

## Decision, as registered

* Gain keeps growing at each doubling: **yes** (0.099 < 0.143 < 0.173 < 0.203).
* Gain at 2²⁶ at least 0.15 bits, system at most 5.12: **yes** (0.203; 5.067).
* **The lead holds at scale.**

## Where the gain comes from (2²⁶ characters)

| longest match in the training text | share of targets | E14 | with suffix memory |
|---|---|---|---|
| none (< 4) | 46.4% | 6.004 | 6.003 |
| 4 | 19.3% | 5.444 | 5.419 |
| 5 | 11.1% | 5.082 | 4.991 |
| 6–7 | 9.9% | 4.293 | 4.024 |
| 8–11 | 6.7% | 3.591 | 2.968 |
| 12–15 | 2.4% | 3.144 | 2.061 |
| 16–23 | 1.7% | 3.013 | 1.247 |
| 24 | 2.4% | 2.991 | 0.398 |

Nothing is lost where there is no match. The longer the match, the larger the gain; at 24 characters the next character costs 0.4 bits instead of 3.0. More text means more and longer matches (36% of targets matched at 2²³, 54% at 2²⁶), which is why the gain grows.

## What this is worth in data (descriptive, not registered)

How much text would the E14 count system need to equal the suffix system? Reading the E14 column along the logarithm of the size:

| suffix system at | E14 system needs | basis |
|---|---|---|
| 2²³ | 1.30× the text | interpolated between measured sizes |
| 2²⁴ | 1.59× | interpolated |
| 2²⁵ | 2.9× | extrapolated with the last measured gain per doubling |
| 2²⁶ | 3.4× | extrapolated the same way |

The extrapolated rows use E14's gain of 0.114 bits for the last doubling; its gains per doubling have been shrinking (0.263, 0.213, 0.114), so if that continues these two rows understate the multiplier. The data multiplier grows with size, which is the unequal-exponent case of `multiplier_grows` in `formal/ilm_theory/IlmTheory/Efficiency.lean`.

Three-parameter power-law fits to four points are weak evidence; for the record they give a floor of 4.68 bits for the suffix system and 4.97 for E14 (root-mean-square error 0.007 and 0.009). Both systems gained less from the last doubling than from the one before, as E22 also saw at 2²⁶; the cause was not investigated.

## Cost

At 2²⁶ characters the whole system (count memory 165 CPU-seconds, suffix array 107, scoring the test 18) took 290 CPU-seconds on two threads of a laptop-class machine and 6.4 GB. The suffix array is 8 bytes per character of text.

## Limits

* One language (Chinese Wikipedia) and one test set. The test articles are disjoint from the training articles, but an encyclopaedia repeats phrases, names and templates more than free prose does; the size of the gain on other kinds of text is not measured.
* The intervals are wide because articles differ a great deal in how much they repeat the training text.
* 2²⁷ characters was not attempted: it does not fit the 9 GB ceiling registered here.
* The weights were fitted by EM on development text for each size, as registered; nothing was tuned on the test targets.

## What follows

The copy expert goes into the working reader (`ilm.reader`), with the text itself as the only extra stored object. The next step on this line is a match that tolerates small differences (one changed character, a different number, a different name), since exact matching is the reason 46% of targets still get nothing.
