# E29: copying from the whole training text, at any length (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Observed limit

The count memory conditions on three characters. Its learning curve has exponent 0.25 and floor 4.4 bits ([E22](learning_curve_law_result.md)); by that law, 4.6 bits would need about 3×10¹⁰ characters, more Chinese than Wikipedia holds. Classes of similar meaning shift the curve by a constant ([E26](meaning_classes_result.md), E28). On the page, exact-match copying of what followed the longest earlier occurrence of the last few characters already pays ([E14](counts_cache_induction_result.md)). The training text is a far larger page.

## One change

One expert is added to the E14 mixture: **corpus induction**. For a target with preceding characters *h*, find the longest suffix of *h*, of length 4, 5, 6, 8, 10 or 12, that occurs in the training text, and propose what followed it there, in proportion to the counts.

* The contexts are stored by a 64-bit hash of the characters; no approximation is otherwise made, and no gradient step is taken.
* A context is taken from the target's own 64-character window only, as in E14.
* Mixture weights are fitted by EM on the development stream, one set for each pair (length of the page match 0–3, length of the corpus match none/4/5/6/8/10/12). The E14 floor and cache decay stay frozen.

A longer match is rarer and sharper. More training text makes long matches more common, so this expert's value should grow with data, which is what a larger exponent means.

## Endpoints

1. Test bits per character at 2²³ training characters, overall and by length of the corpus match, paired against the frozen E14 system (article bootstrap). The share of targets at each match length.
2. The learning curve from 2¹⁸ to 2²³ characters (and 2²⁴, 2²⁵ if they fit the memory ceiling) for E14 and for E14 with corpus induction; each fitted by h + A·n^(−γ) with a common grid of sizes.

## Decision

* **Corpus induction pays** if the paired difference at 2²³ has an upper bound below 0; **worth having** if the gain is at least 0.02 bits.
* **The exponent rises** if the gain in bits is larger at 2²³ than at 2¹⁸ and at 2²⁰ (it grows with data), and the fitted γ exceeds E14's on the same sizes.
* Otherwise the advantage is a constant, and the report says so.

## Resources

CPU only, one thread, 8 GB, 40 minutes. No other set of lengths and no rerun.
