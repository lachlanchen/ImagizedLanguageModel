# Sampling visual alternatives while learning the whole alphabet

[Lean proof](../formal/ilm_theory/IlmTheory/VisualCandidates.lean) · [Scoped axiom report](evidence/visual_candidates/axioms.txt) · [Loss](../RadialSpacesLearning/research/visual_features/learning.py) · [Tests](../RadialSpacesLearning/tests/test_visual_features.py)

A line camera must compare an observation to tens of thousands of possible glyphs. It also sees extremely unequal frequencies. The [original training lines](../RadialSpacesLearning/evidence/stream-v1/visual-features/coverage.json) contain 2,885,942 nonspace positions, yet only 6,578 of the 28,533 nonspace print addresses. The additional 17,124 lines cover all addresses. Printing an infrequent mark does not teach its meaning.

We sample 2,048 alternative pictures per mini-batch and include the correct picture for each observed site. At inference all distinct reference *measurements* compete. Several reference pictures can have indistinguishable measurements. The classifier cannot recover the difference from that representation. These are two different economies. The first saves comparisons during training. The second avoids fitting a learned classification row for each candidate. The reference pictures and derived comparison table still take space.

## Why use the proposal in training?

Consider one visual observation. Write $p(a)$ for the true conditional class probabilities, $s(a)>0$ for the raw predicted weights and $q(a)>0$ for the proposal. In this study $q$ gives half of its mass to a uniform draw and half to the empirical distribution of the original training lines. Draw a correct class once and the other positions independently from $q$, with replacement. If the correct position $i$ is hidden uniformly at random in a list $x$, conditioning gives

$$
\Pr(i\mid x) = \frac{p(x_i)/q(x_i)}{\sum_j p(x_j)/q(x_j)}.
$$

The known proposal removes the effect of how often a negative appears. The camera scores each position by $\log s(x_i)-\log q(x_i)$. Competing copies of the same class stay in the list, with equal logits. Removing duplicate positions changes the experiment.

The formal calculation proves that always putting the true example first gives the same expected loss as randomizing the index. For strictly positive true probabilities and at least two positions, a scorer achieves the smallest possible expected loss exactly when its raw weights have the right ratios. For necessity, every possible list has positive density. Equality in the finite log-loss inequality forces all the conditional probabilities to agree. Put any pair of classes into two positions, take the ratio and cancel the proposals. For sufficiency, proportional weights give those same probabilities. Without the correction, an unrestricted scorer instead learns ratios of $p/q$. Sharing negative draws between sites leaves each marginal expectation intact by linearity, though gradients can be correlated.

This is the ranking form of noise contrastive estimation. See [Ma and Collins](https://arxiv.org/abs/1809.01812) and [van den Oord, Li and Vinyals](https://arxiv.org/abs/1807.03748). The implementation uses a shared sample, a fixed visual dictionary and a bounded spherical scorer. The proof checks the candidate-position objective used here. It does not imply that its stochastic gradients equal full softmax gradients, that a finite training run reaches the optimum, or that assigning identities to glyphs solves reading.

## Where the argument stops

The theorem assumes positive probabilities. A deterministic label at an exactly specified picture can violate this assumption. A score of the form $\exp(\tau u^\top k_a)$ with unit directions cannot give odds above $\exp(2\tau)$ even before accounting for the actual geometry of the keys. There are additional supervised and predictive losses. Correlated print errors on a page can destroy an answer even when the single-glyph score is good. The [held-out page comparison](../RadialSpacesLearning/evidence/stream-v1/visual-reading/protocol.md) therefore scores the complete physical quotation and its spelling.

The [numeric test](../RadialSpacesLearning/tests/test_visual_features.py) enumerates all 27 three-position draws for unequal priors, checks the conditional loss and its gradient, and checks a three-way collision. The Lean 4.12 check rebuilds the [finite information theory file](../formal/ilm_theory/IlmTheory/Information.lean) and checks the nine named results locally. It is a scoped audit. The older umbrella count is unchanged.
