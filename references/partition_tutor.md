# Teaching a smaller visual writer with two conditional distributions

A teacher and a student can address the same picture without knowing its spelling. In the [small writer study](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/student/protocol.md) this happens at a training step where the correct action is to draw one of 37,729 images. The teacher gets an intact history. The student sees the same page with some strokes in earlier answers weakened or masked. Both histories end before the new drawing.

[Distillation](https://arxiv.org/abs/1503.02531) uses a teacher distribution as a target. Sampling can reduce the volume of logits that a large teacher must expose, as in [Sparse Logit Sampling](https://arxiv.org/abs/2503.16870). Our hierarchy instead allows us to evaluate a part of the distribution exactly and to integrate all the alternatives within a sampled group. We can reuse the student row already required for ordinary supervised learning.

## Which expectation is preserved?

Use the [partition of physical images](glyph_law.md). Model the 256 most frequent pictures as singleton groups. There are another 146 groups of 256 and one of 97. Write $p_i$ for the root probability under the teacher, $q_{ij}$ for its probability within group $i$, $u_i$ for the student's negative log root probability and $y_{ij}$ for the student's negative log conditional probability. A singleton has zero conditional cost. Put $m_i=\sum_j q_{ij} y_{ij}$ and $c=\sum_i p_i u_i$.

For a supervised label in a multi-picture group, use that group as the anchor. For a singleton, use the most probable multi-picture group under the teacher. Sum the teacher masses of the other multi-picture groups to obtain $a$. On these groups choose $I$ with probability $r_i=p_i/a$. Set $r_i=0$ elsewhere. If $a=0$, any normalized sampling law gives the same deterministic result. Our estimator is

$$
 X=c+\sum_i(p_i-a r_i)m_i+a m_I.
$$

Only the anchor needs a nontrivial conditional calculation in the sum. Averaging over $I$ gives $c+\sum_i p_i m_i$, exactly the teacher's cross-entropy against the student on complete pictures. The choice of anchor can depend on the training example. With the teacher and sampling law fixed, the same finite identity applies coordinate by coordinate to derivatives in the student. Thus the estimate of the gradient is unbiased. This argument concerns the supervised drawing position. It does not sum the probabilities of all ways of writing a sentence, which may also include copying long intervals.

## Which variance decreases?

Compare with evaluating the root exactly and estimating the conditional contribution with a single local surprise $Y=y_{ij}$ after sampling $i\sim p,j\sim q_i$. For $\mu=\sum_i p_i m_i$,

$$
\begin{aligned}
 \mathrm{Var}(X)&=a^2\mathrm{Var}_r(m_I)\\
 &\le a^2\sum_i r_i(m_i-\mu)^2\\
 &\le a\sum_i p_i\sum_j q_{ij}(y_{ij}-\mu)^2
 =a\mathrm{Var}(Y).
\end{aligned}
$$

The first bound follows by centering at an arbitrary constant. The second uses $a r_i\le p_i$ and the nonnegative variance within each group. The result applies to each scalar derivative as well. Features, verbs and copy-address supervision have separate costs.

There is **no universal variance ordering** against a single sampled *joint* surprise $u_i+y_{ij}$. Take a student uniform on the actual pictures. The sampled joint surprise is always $\log 37729$. Now place positive residual teacher mass in a group of size 256 and in the last group. Their conditional costs $\log 256$ and $\log 97$ differ, so $X$ varies. The [counterexample](../RadialSpacesLearning/tests/test_ilm_partition.py) uses the entire physical layout. One can subtract the known $\log |i|$ from each conditional term and integrate that baseline exactly. This would eliminate the example's variation in the *value*. Such a constant shift leaves the sampled gradient unchanged. The training comparison keeps the registered uncentered estimator.

## Numerical limits

[The first 16 training drawings](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/student/transfer.json) were all singletons. On the [separate rare-picture check](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/student/rare.json), all 16 distinct images seen one to eight times in the original census had smaller loss variance than single sampled joint surprises. The mean variances were about 0.0091 and 0.692 squared nats respectively. The sampled groups carried a mean residual mass of 0.726. This is a loss calculation at initialization on selected training prefixes. It provides no estimate of training time saved or gains in free language. The corresponding final-group checks use substituted target labels because that entire group had no positive counts in the census.

[Eight statements](../formal/ilm_theory/IlmTheory/PartitionTutor.lean) were checked under Lean 4.12.0 against the existing library. They use finite real-valued sums. The [scoped axiom listing](evidence/partition_tutor/axioms.txt) is separate from the umbrella audit. The statements do not certify floating-point operations or random number generation. From the project root, with the recorded toolchain and dependencies available, run

```sh
cd formal/ilm_theory
f=IlmTheory/PartitionTutor.lean
(cat "$f"
 echo
 awk '/^theorem / {print "#print axioms IlmTheory.PartitionTutor."$2}' "$f"
) | lake env lean -j1 --stdin | cmp - ../../references/evidence/partition_tutor/axioms.txt
```
