# E36 result: the copy memory over twice the text

Protocol: [suffix_memory_2p27_protocol.md](suffix_memory_2p27_protocol.md), registered before the code. Evidence: `references/evidence/e36_suffix_memory_2p27/result.json`. Script: `scripts/e36_suffix_memory_2p27.py`.

**The lead still grows. With the count tables of 2²⁶ characters and the copy memory given 2²⁷ (134 million) characters, the system scores 4.985 bits per character on the 262,144 test targets, inside the registered prediction of at most 5.04: 0.285 bits below the count system (5.270) and 0.082 below E31's system with the copy memory over 2²⁶ (5.067; interval 0.047 to 0.131). 59.0% of test characters have a match of four or more characters in the text (predicted at least 58%).**

| Text given to the copy memory | Gain over the count system of the same run | Test characters with a match |
|---|---|---|
| 2²³ | 0.099 | 36% |
| 2²⁴ | 0.143 | 42% |
| 2²⁵ | 0.173 | 48% |
| 2²⁶ | 0.203 | 54% |
| 2²⁷ (counts of 2²⁶) | **0.285** | **59%** |

By the length of the longest match (mean 7.2 characters where there is one):

| Longest match | Share of test characters | Count system alone | With the copy memory |
|---|---|---|---|
| no match | 41.0% | 6.02 | 6.02 |
| 4 | 20.4% | 5.51 | 5.42 |
| 5 | 12.4% | 5.22 | 5.07 |
| 6-7 | 11.2% | 4.47 | 4.14 |
| 8-11 | 7.5% | 3.72 | 3.01 |
| 12-15 | 2.7% | 3.32 | 2.06 |
| 16-23 | 2.0% | 3.29 | 1.21 |
| 24 | 2.8% | 3.31 | 0.42 |

* **Decision: the lead still grows** (score at most 5.04).
* Where the last 24 characters have been seen before, the next character costs 0.42 bits against 3.31 for the counts.
* Cost: 196 CPU-seconds to build the suffix array of 134 million characters (1.0 GB), 14 to query it for the test; peak memory 6.7 GB; the counts 110 CPU-seconds. No gradient step.
* The counts could not be given the same text: their tables for 2²⁷ characters do not fit the machine. The copy memory needs eight bytes per character and no tables.
