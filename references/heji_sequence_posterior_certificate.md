# Exact visual sign posteriors on a line of known length

A picture supplies a distribution $q_t$ over the fitted Heji sign IDs. The likelihood multiplier at site $t$ is $e_t(a)=q_t(a)/p(a)$, where $p(a)>0$ is the sign's empirical FIT frequency. A missing picture supplies $e_t(a)=1$ for every sign. Thus the initial weight $p(a)e_1(a)$ recovers the CNN distribution on an isolated pictured sign. The supplied sequence length and segmentation are inputs. The reader estimates sign identities conditional on those inputs. [Reader protocol](oracle_account_reader_protocol.md)

## Sparse recursions and probability checks

For a transition from sign $a$ to $b$, let $C_a=\sum_b c_{ab}$, $s_a=8/(C_a+8)$ and $R_{ab}=c_{ab}/(C_a+8)$. The transition $T_{ab}=s_a p_b+R_{ab}$ sums to one across each departure row. A departure with no observed successor uses $p$ exactly.

For a left message $f$, a following observation $e$ and a right message $g$, the two updates are

$$
F_b=e_b\left[p_b\sum_a f_a s_a+\sum_a f_aR_{ab}\right],
\qquad
B_a=s_a\sum_b p_b e_b g_b+\sum_b R_{ab}e_b g_b.
$$

The left message uses incoming edges. The right message uses outgoing edges and the **next** site's evidence. Each step takes work proportional to the number of sign IDs plus the number of stored directed edges. At a cut, $Z=\sum_a f_a g_a$ equals the sum of the weights of all complete paths. The site posterior is $f_a g_a/Z$ for $Z>0$. Positive backoff gives every transition positive mass when the FIT prior is positive, so a nonzero observation vector at every site suffices. Across the following edge the posterior is $f_aT_{ab}e_b g'_b/Z$, with $g'$ the message to the right of the following site. Its row and column sums recover the two neighboring site posteriors. Arbitrary nonzero common factors on individual messages cancel in the normalized site posterior. Multiplying the recorded forward scales reconstructs the unnormalized message and hence $Z$ when the final message sums to one. Here $Z$ is the normalizer of the sign-path weights with the supplied likelihood ratios. A probability density for the original pixels would require an observation model for those pixels. [Lean derivation](../formal/ilm_theory/IlmTheory/SignPosterior.lean)

## What reversal can distinguish

When $p_aT_{ab}=p_bT_{ba}$ for all pairs, every directed path has the same prior-times-transition weight when read backwards from $p$. Reversing the evidence and realigning the path preserves its observation product, partition and all site posteriors. Conversely, two-site point-mass probes isolate each ordered flow. Equality of their forward and backward partitions for every pair implies detailed balance. This converse concerns the family of all such probes. One finite line or its selected labels can agree in both directions for many other reasons.

The exhaustive fixture exhibits two distinctions. With point-mass observations both orientations give the same realigned, fully determined identities even when their partitions differ. With entirely missing pictures and a row-stochastic transition, the partition is one in either orientation. A nonstationary initial prior can nevertheless give different predictions near the two ends of the line. Reversal therefore tests the direction and boundary behavior of this fitted chain together. [Explicit path enumeration](../scripts/heji_posterior_reference.py) · [Fixtures](../tests/test_heji_posterior_reference.py)

The 21 new public theorems passed Lean 4.12 and the full axiom audit. The umbrella contains 1,037 audited results in 77 modules with 600 proof citations. The separate SpanGrammar audit brings the distinct total to 1,046. The old canonical audit is a byte-identical prefix. The only axioms in the combined audits are `propext`, `Classical.choice` and `Quot.sound`. [Kernel output](evidence/ilm_theory_axioms.txt) · [Proof graph](evidence/dynamics/lean_graph.json)

## Original FIT replay

Recounting all admitted Heji training rows reproduced the deployed order of 1,541 IDs, their 70,785 pictured labelled occurrences and the exact raw count matrix. Its 48,834 adjacent observations occupy 10,792 distinct directed edges. The 335 rows without observed successors back off entirely to the prior. The audit used both original views of the first 32 registered FIT groups, giving 161 positions per view. All 27 missing facsimile cells returned exactly the prior as their optical distribution. All 161 rubbing cells were pictured. [Registration](heji_sequence_posterior_audit_protocol.md) · [FIT replay code](../scripts/replay_heji_posterior.py)

Every maximum-posterior sign agreed between the deployed SciPy reader and the independent dense recurrence, in original order, reversed order and the hash-sorted control. The largest absolute probability differences were $8.88\times10^{-16}$, $1.33\times10^{-15}$ and $9.99\times10^{-16}$ respectively, against the registered $10^{-10}$ tolerance. Only 4 of the 64 original-order posterior arrays were bit-identical. A probability fingerprint therefore identifies a particular numerical execution. At the middle adjacent pair in each of the 60 strips of length at least two, summing every pair probability reproduced both deployed site marginals to within $3.45\times10^{-15}$. Forward scale products and the independently unscaled contractions agreed to $3.56\times10^{-15}$ in log partition. [Per-line results and resource measurements](evidence/heji_sequence_posterior/replay.json)

| One-CPU measurement | Deployed sparse kernel | Dense reference |
|---|---:|---:|
| Median warm time for all 64 strips | 0.0320 s | 1.3982 s |
| Transition and prior arrays | 296,000 bytes | 19,009,776 bytes |
| Fresh worker peak resident memory | 534.39 MiB | 551.98 MiB |
| Peak increase over the worker's pre-build baseline | 0.88 MiB | 18.25 MiB |

The sparse kernel was **43.75 times as fast** in three paired warm passes with identical cached CNN distributions. Both timed methods returned complete site posteriors. Sparse storage includes incoming and outgoing CSR matrices, the row backoff coefficients and the empirical prior. Dense storage includes the full float64 transition and prior. The separate process peaks also include Python, Torch, SciPy and the cached evidence. The timings apply to the sequence computation on these FIT lengths. CNN inference, image loading and held-label comparison are outside that measurement.

Realigning a reversed line changed the selected sign at 87/161 facsimile positions and 94/161 rubbing positions on these FIT groups. The forward and reversed log partitions differed by more than $10^{-10}$ in 30/32 groups in each view. These observations establish directional sensitivity. Deciding which orientation better matches the edition requires a separate label comparison.
