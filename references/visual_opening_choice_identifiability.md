# What an observed second-clause opening identifies

Of 65,536 WikiSplit training revisions, 12,530 supply a writable opening at the registered cut and longest sufficient suffix. On 345 of those pages, copying an earlier span and taking an entry from the pictured bank produce identical word images. The training pair fixes the opening in each case. Any allocation of those 345 pages between the two matching actions reproduces the same observations. [Trial protocol](visual_opening_choice_protocol.md) · [Training census](evidence/visual_opening_choice_training/census.json)

## Likelihood of the ink

Fix a source, cut and resume. Let $a$ be a legal action, $e(a)$ the ordered word images it writes, and $w_a$ its joint mass, including any gate for the action family. For an observed opening $y$, its likelihood under a stochastic writer is

$$
L(y)=\sum_{a:e(a)=y} w_a.
$$

For a single softmax over action logits $z_a$, the negative log likelihood is $\log\sum_a e^{z_a}-\log\sum_{a:e(a)=y}e^{z_a}$ when the matching set is nonempty. An unsupported target has zero opening likelihood under that repertoire. If cut and resume are latent as well, the same sum runs over complete plans that render both observed clauses, weighted by their boundary and opening probabilities. The training counts below condition on the registered boundaries. [Lean derivation](../formal/ilm_theory/IlmTheory/OpeningChoice.lean)

For a matching action, the model's conditional share after observing $y$ is $w_a/L(y)$. With one copy address and one bank address, all splits of a fixed total $w_C+w_B$ give the same surface loss. A loss with separate half labels instead contains $-\tfrac12\log w_C-\tfrac12\log w_B$ and favors an equal split at a fixed total. The half-label convention therefore resolves an ambiguity that the surface likelihood leaves open. The conditional shares depend on the model supplying the weights.

For the registered writer, let $g_C$ be the copy vote, $p_i$ the start mass, $p_{j|i}$ the conditional end mass, $b_k$ the vote for bank entry $k$, and $g_E$ the empty vote. For source words $x$, bank surfaces $B_k$, and the four retained starts $K$, the decoder pools

$$
S_K(y)=g_C\sum_{i\in K}p_i\sum_{j:x[i:j]=y}p_{j|i}
       +\sum_{k:B_k=y} b_k+g_E\,\mathbf{1}_{y=()}.
$$

Here the bank sum covers nonempty entries. The unavailable vote participates in the acceptance threshold. Starts outside $K$ retain their original mass in the denominator. The retained scores can sum to less than one. They are empirical support scores with no measured calibration. The half vote to each matching family and the leftmost matching pointer are the estimator's specified training labels. [Estimator and decoding rule](visual_opening_choice_estimator.md)

## Identifiability and selection

For unrestricted stochastic action weights on a fixed page, **a mean action statistic is determined by the full surface distribution exactly when it is constant among actions emitting the same surface**. Sufficiency follows by expressing its mean as a sum over surfaces. For necessity, put unit mass first on one action and then on a second with the same surface. Every surface probability stays the same. Any statistic assigning different values to those two actions changes. A single observed revision supplies a likelihood contribution for its own surface. It does not supply the entire surface distribution. [Machine-checked criterion](../formal/ilm_theory/IlmTheory/OpeningChoice.lean)

Take the statistic to be the indicator of a source copy. Assigning exactly one compatible action to each writable training opening gives **398 through 743 copies**, inclusive. Each integer is attainable by assigning the corresponding number of the 345 shared pages to copying. Bank assignments range from 11,787 through 12,132 and sum with copies to 12,530. In 32 pages, the same opening occurs at two or more legal source offsets. Across all writable pages, 371 have multiple matching actions and 12,159 have exactly one. The catalogue determines legal addresses, possible family counts and the estimator's conventional pointer targets. A bank-only pronoun, for example, can denote someone named in the source. Literal availability supplies no antecedent annotation or evidence about which route a human editor used. [Action multiplicities and bank-entry votes](evidence/visual_opening_choice_training/census.json)

Selection also changes the interpretation of the gate. The old exact-copy selection admits 743 pages and all 743 have a nonempty copy. There are zero observed empty openings even among the 25,478 newly licensed resumes. If a likelihood conditions on a retained edit set of positive mass, a common attempt probability cancels from its numerator and denominator. Conversely, an unconditional binary fit given only successful attempts receives only positive labels. Neither observation estimates when leaving the source unchanged is preferable. The new estimator has 12,948 explicit unavailable labels at licensed resumes. These label failure to realize the particular reference opening. They do not label whether an alternative faithful revision exists. [Selection theorem](../formal/ilm_theory/IlmTheory/OpeningChoice.lean) · [Estimator](visual_opening_choice_estimator.md)

## Raw training recount

| Count at the registered boundaries | Bank-building half | Subsequent training half | All training |
|---|---:|---:|---:|
| Pages | 32,768 | 32,768 | 65,536 |
| Exact first clause | 15,723 | 15,652 | 31,375 |
| Exact first clause and sufficient resume | 12,675 | 12,803 | 25,478 |
| Nonempty copy only | 136 | 262 | 398 |
| Nonempty bank only | 5,987 | 5,800 | 11,787 |
| Both families | 269 | 76 | 345 |
| Empty | 0 | 0 | 0 |
| Unavailable at this resume | 6,283 | 6,665 | 12,948 |
| Writable reference opening | 6,392 | 6,138 | 12,530 |

The raw audit authenticated the WikiSplit training archive and each accepted row, rerendered all three word sequences on every page, checked their digests against the training locators and checked exclusion of the development band source. It independently recovered all 256 bank entries, their ranks, frequencies and first locations. The earlier count of 6,144 on the subsequent half allowed any sufficient suffix. Exactly six additional pages can use a bank entry with a shorter suffix. [Raw audit code](../scripts/audit_opening_choice_actions.py) · [Earlier availability census](clause_opening_availability_result.md)

The resulting supervision comprises 31,375 cut labels, 25,478 resume/context labels and 743 nonempty copy pointer pairs. There are 776 matching source addresses before the leftmost convention. The registered unweighted opening votes sum to 570.5 copy, 11,959.5 bank, zero empty and 12,948 unavailable. The receipt gives literal votes for each frozen bank index in half-vote units. These totals precede neighbour selection and similarity weighting. [Training receipt](evidence/visual_opening_choice_training/census.json)

## Consequences for measurement

- **Copy availability and abstention.** On a selected panel with $M$ targets outside the permitted repertoire, abstentions plus wrong attempted surfaces must number at least $M$. With the bank disabled and the registered boundaries supplied, at most 743 of the 12,530 writable training references can be reproduced. A policy that always attempts a copy must miss at least 11,787 of them (94.07%). Even with the bank enabled, 12,948 of all 25,478 licensed resumes lack an exact action. Report the denominator, abstentions and exact misses separately. Grammar and faithfulness require their own observations. [Finite-panel bound](../formal/ilm_theory/IlmTheory/OpeningChoice.lean)
- **Cost of retaining four starts.** For any surface, restoring all legal starts can raise its pooled score by at most $D=g_C\sum_{i\notin K}p_i$. A lead over every competing surface greater than $D$ certifies the same winner under exhaustive start scoring, including competitors with zero retained score. After the boundary and similarity checks, if the largest retained score plus $D$ is below the acceptance threshold, the score-based rejection also survives exhaustive scoring. The retained winner margin and discarded copy mass can therefore diagnose pruning without a provenance label. [Discarded-mass proof](../formal/ilm_theory/IlmTheory/OpeningChoice.lean)
- **Bank attribution.** A shared winner can keep exactly the same pixels when the bank is disabled. Record the pooled surface and acceptance in each condition alongside the winning surface's separate copy and bank contributions. The largest-contribution attribution is reproducible from the scores. It cannot establish a semantic origin for those pixels. [Registered matched control](visual_opening_choice_estimator.md)

Reproduce the census with `python3 -m scripts.audit_opening_choice_actions`. From `formal/ilm_theory`, run `lake build IlmTheory` and `lake env lean Audit.lean` with the pinned Lean 4.12.0 toolchain. The seven opening-choice declarations are included in the project axiom audit. All numerical counts above concern the authenticated training pages. [Axiom audit](evidence/ilm_theory_axioms.txt)
