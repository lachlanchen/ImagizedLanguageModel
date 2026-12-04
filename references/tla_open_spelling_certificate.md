# Exact sparse scoring of unseen Egyptian spellings

An unseen pictured word can receive any analysis attested in FIT. The ordered reader combines four levels of spelling counts with counts from neighboring words. For a given query, tuples absent from every matching count table still receive positive probability. Their relative scores can be recovered from the prior. This permits a certificate for the winner while preserving the contributions of those tuples to every lemma, transliteration, part of speech and grammatical gloss. [Estimator](tla_open_spelling_protocol.md) · [FIT-only diagnostic registration](tla_open_spelling_certificate_protocol.md)

### FIT replay and measured cost

All 32 modified FIT sources produced exactly the same output records under both PNG interfaces. The comparison checked all 412,672 normalized tuple probabilities before display, all 32 normalizers, every ranked label and probability in each top-eight list, confidence, authentic FIT addresses and dictionary metadata. The 152 other, already addressed words retained their original records. Repeating the last sign creates a novel spelling without supplying a gold reading for it, so these figures measure scoring parity.

| On the same 32 PNGs | Exhaustive | Sparse |
|---|---:|---:|
| Tuple or prior-class entries evaluated in the square-root join | 412,672 | 103,183 |
| Median warm time per 32 PNGs, ten passes | 120.22 ms | 124.94 ms |
| Observed warm range per 32 PNGs | 110.18–230.40 ms | 106.90–144.08 ms |

The queried views had 118,031 posting entries in total. They touched 16–8,128 distinct tuples per source, with median 2,928 of 12,896. The sparse join also evaluated 153 prior-frequency representatives per query. On this one pinned CPU, the sparse path was **3.9% slower** by the ratio of median end-to-end times and slower in eight of the ten paired passes. The elapsed times include image decoding, known-word handling, posting access, exact normalization, ranking and constructing the returned records. The sparse-only index took 2.52 ms to initialize before timing. Fewer nonlinear join evaluations did not yield a measured speed gain on these sources. Both states were warm, and every timed pass is retained. [Per-query certificates and timings](evidence/tla_open_spelling_certificate/fit_replay.json)

### Which scores must be evaluated?

For one observed view \(v\), write \(n_v\) for its FIT occurrence count, \(C_v(a)\) for the count of tuple \(a\), \(k\) for its pseudocount strength and \(w_v\) for its query weight. Put \(t_v=(w_v/\sum w)/(n_v+k)\). The update at that level is

$$
P'(a) = \left(k\sum_v t_v\right)P(a) + \sum_v t_v C_v(a).
$$

A level with no observed views uses multiplier one and increment zero. Expanding over the four levels gives \(P_4(a)=\lambda P_0(a)+E(a)\), where \(\lambda\) is the product of the multipliers and the posting surplus \(E\) is nonnegative. The neighbor stage similarly gives \(C(a)=\mu P_0(a)+F(a)\). With \(p=P_0(a)>0\) and \(r=\sqrt{\mu+F(a)/p}\), the unnormalized joint score is

$$
Q(a)=\lambda\sqrt{\mu}\,p
     + E(a)r
     + \frac{\lambda F(a)}{r+\sqrt{\mu}}.
$$

This form follows by multiplying the difference of the square roots by their sum. Both correction terms are nonnegative. Outside the union of the matched postings they vanish exactly. The largest omitted score is therefore attained by a highest-prior omitted tuple, with the original lexical order resolving ties. For a lemma with both posted and unposted tuples, start with \(\lambda\sqrt{\mu}\,P_0(\text{lemma})\) and add the corrections of its posted tuples. Comparing only the posted tuples' masses would lose part of that lemma's probability. Among completely untouched lemmas the highest prior again gives the attained upper bound. The same argument applies to each reported field and to a shared normalizer obtained by summing all masses. [Lean proofs](../formal/ilm_theory/IlmTheory/OpenSpelling.lean)

### Matching the frozen numerical implementation

Algebraic reassociation can change a floating tie. The implementation keeps the frozen reader's arithmetic order for each posted tuple and for one representative of every distinct integer FIT frequency. Tuples of equal frequency outside every posting undergo exactly the same floating operations. Scattering their representatives once in original tuple order reproduces the exhaustive normalizer and unconditional probabilities, including their rounding. This final scatter uses an array of the full tuple count. The source interface passes already addressed spellings to the frozen reader. [Callable sparse reader](../ilm/tla_sparse_spelling.py)

For each field, score the labels touched by the query plus the first eight untouched labels by prior. A label's exact subtotal includes all its constituent tuples in their original order. Let \(q_c\) denote the normalized probability of an untouched tuple of frequency \(c\). For an untouched field label of frequency \(s\), the sum before floating addition is at most \(s\max_c(q_c/c)\). With positive normal terms and at most \(n\) additions, round-to-nearest increases that upper bound by at most a factor \(1/(1-n2^{-53})\). The implementation rounds the bound outward and scores every additional label whose bound can meet eighth place, including equalities. If the numerical preconditions fail, it extends the comparison to all remaining labels. This keeps exact ties and witnesses in the released order. The complete-record and timing comparison uses the same source PNGs for both readers. [Reproduction](../scripts/replay_tla_sparse_spelling.py)


The module adds nine public Lean 4.12 theorems. The library built and all 1,003 public declarations across 74 imported modules passed the axiom audit. The nine separately audited span-grammar declarations bring the distinct union to 1,012. Only the standard `propext`, `Classical.choice` and `Quot.sound` axioms appear. The rank-bound expansion was unnecessary on the 32 FIT-derived queries; a separate synthetic fixture forces expansion at a tied eighth place. Another fixture checks a partly touched lemma that wins the marginal despite losing joint MAP. [Axiom audit](evidence/ilm_theory_axioms.txt) · [Numerical fixtures](../tests/test_tla_sparse_spelling.py)
