# Which edge of a visual answer should be predicted first?

Two equally frequent answers, $\mathtt{a}$ and $\mathtt{ab}$, cost one bit in a parallel prediction task with two slots. The first slot is always $\mathtt{a}$. The second contains either a vacancy or $\mathtt{b}$. Count the same answers from the last mark and both slots become uncertain. The cost rises to two bits. Replace $\mathtt{ab}$ by $\mathtt{ba}$ and the comparison reverses. The model may still write every answer from left to right.

In the [bilingual practice experiment](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/agreement/protocol.md), an auxiliary training layer sees the writer's state before its first action. It guesses six positions simultaneously. Vacancies occupy the unused suffix. Each active class is a 16 by 16 drawing. All three writers learn from the same forward drawing objective. The auxiliary layer counts from the first mark, counts from the last mark or predicts from a detached state. Deployment discards it. [Gloeckle and colleagues](https://arxiv.org/abs/2404.19737) also train with multiple future predictions. [McLeish and colleagues](https://arxiv.org/abs/2405.17399) represent digit positions in the input. Here only the indexing of auxiliary training targets changes.

## The unrestricted optimum

Fix a value of the state $Z$ and let $N$ denote the unknown number of marks, at most $K$. Use $A_j$ for the mark at position $j$ when counting forwards and $B_j$ for the same position counted backwards from the last mark. Both are vacant when $j>N$. A parallel prediction specifies a distribution for each position and adds the log losses. The minimum is the sum of the marginal entropies, attained by reporting each true marginal. Dependence between the target marks is allowed.

Knowing $N=n$ makes the two arrangements permutations of one another. At constant width, even a restricted set of separate classifiers with the same architecture gives the same loss after permuting the classifiers. This also preserves the exact derivative with respect to the shared state wherever it exists. At variable width the optimal sums obey

$$
  R_A^* - R_B^* =
  \sum_{j=1}^K \left[I(A_j;N\mid Z)-I(B_j;N\mid Z)\right].
$$

To see this, expand each entropy as a conditional entropy given $N$ plus a mutual information. At each $n$ the two conditional sums are equal. Average over $n$ and then over states. The identical argument covers any two indexings related by a permutation that depends only on $N$ at fixed $Z$.

## How much can either direction win?

The slots reveal additional length information through the empty suffix. This information is the same in both directions and can be removed from the bound. At a fixed state $z$ define

$$
 b_j=\Pr(N\ge j\mid z),\qquad w_j(n)=\Pr(N=n\mid z,N\ge j).
$$

A slot has entropy $h(b_j)$ for occupancy plus $b_j$ times the entropy of its occupied mark. The sum of occupancy terms cancels. At each length the weight $b_j w_j(n)$ is the same for all occupied positions and zero elsewhere. Thus the sum of weighted within-length mark entropies cancels as well. For each indexing the remaining term is a sum of conditional mutual informations, each between zero and $b_j H(w_j)$. Subtracting the sums gives the sharp bound

$$
  |R_A^*(z)-R_B^*(z)|\ \le\ \sum_{j=1}^K b_j H(w_j).
$$

An always empty position contributes zero. The same bound after averaging over states controls the absolute difference of the expected costs. In a loss averaged over $K$ slots, divide both sides by $K$.

For any distribution of lengths, take the first $N$ entries of a fixed sequence of $K$ distinct marks. Each occupied position counted forwards is constant. Each occupied position counted backwards identifies the length exactly, since the mark at position $j$ has index $N-j+1$. This attains the bound whenever the alphabet has at least $K$ marks. Reversing each prefix attains the opposite sign. If length is already determined by the representation, both optimal costs coincide.

## What the bound measures

A trained affine layer can have a different excess loss in each direction. The encoder can also change during training. The theorem bounds the difference of optimal parallel losses for a fixed representation. Greedy writing accuracy, the exact autoregressive sequence likelihood and a learned network's own excess loss are separate measurements. The [empirical calculation](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/agreement/bound.md) uses fixed groupings of the training data. It checks the identity, the bound and tight examples without fitting a predictor.

The [Lean file](../formal/ilm_theory/IlmTheory/AnswerEdge.lean) uses natural logarithms. Dividing all terms by $\log 2$ gives bits. Fourteen statements cover the finite mixture law, the parallel optimum, fixed-width invariance, the gap identity, the vacancy decomposition and the bound. The attainment construction above is a direct argument and has separate numerical fixtures. The [axiom record](evidence/answer_edge/axioms.txt) is scoped to this module under Lean 4.12.0 and is separate from the full library audit.

```sh
cd formal/ilm_theory
f=IlmTheory/AnswerEdge.lean
(cat "$f"
 echo
 awk '/^theorem / {print "#print axioms IlmTheory.AnswerEdge."$2}' "$f"
) | lake env lean -j1 --stdin | cmp - ../../references/evidence/answer_edge/axioms.txt
```
