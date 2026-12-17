# Omitting improbable alignments from a visual question

[Lean proof](../formal/ilm_theory/IlmTheory/SparseRuns.lean) · [Scoped axiom report](evidence/page_flow/axioms.txt) · [Implementation](../RadialSpacesLearning/equisymbol/flow_runs.cpp) · [Experiment](../RadialSpacesLearning/evidence/stream-v1/page-flow/protocol.md)

Given an uncertain reading of a page, what is the probability of seeing a particular sequence of marks somewhere on it? In the [full computation](visual_runs.md), the answer to this question supplies two features per sequence length on the question side. The possible sequence lengths are 1, 2, 4, 8 and 16. The page features instead ask whether each particular position matches any distinct sequence. Those features keep the full computation.

## Which events have to be remembered?

Let $A_i$ be the event of a match starting at position $i$, with length $k$ and specified appearance pattern $w$. Let $S$ be the set of starts retained for this pattern. This set can depend on all of the optical probabilities. It is fixed before sampling the unknown page. Define $F_i$ as the event that $i$ is the first **retained** match. A discarded start has $\Pr(F_i)=0$ even if its match probability is positive.

A frequent mistake is to subtract every earlier match when updating survival. Two earlier matches may occur in the same string. Instead, the events $F_i$ are mutually exclusive. At retained start $j$, account for earlier nonoverlapping first matches through their survival probability. For overlapping first matches only the as yet unseen suffix of the new event remains to be tested. Under the optical product law, with $f_i=\Pr(F_i)$, $u_j=\Pr(A_j)$ and $p_x$ the distribution of the mark at site $x$,

$$
f_j =
 \left(1-\sum_{i+k\le j} f_i\right)u_j -
 \sum_{\substack{i<j<i+k\\ w_{j-i:k}=w_{0:k-(j-i)}}}
 f_i\prod_{r=k-(j-i)}^{k-1} p_{j+r}(w_r).
$$

The second sum needs at most $k-1$ starts, including those whose substring can overlap with itself. Earlier retained starts remain relevant only through one cumulative sum. Thus an array of sixteen records suffices for this recurrence. The returned approximation is $\sum_j f_j$.

## The approximation budget

The missed event is that the pattern occurs but all its starts belong to the omitted set. The probability difference is nonnegative and bounded above by $\sum_{i\notin S}\Pr(A_i)$, even for dependent windows. To see this, on every string on which the two tests disagree, charge the probability of that string to one of its discarded matches. Summing over **all** discarded matches may count a string several times, but cannot miss one. The Lean result *discarded_sum* proves this indicator inequality without assuming that different windows are independent.

The product law makes $u_j=\prod_{i=0}^{k-1}p_{j+i}(w_i)$ available before the recurrence. Discard only starts with $u_j\le 2^{-36}$. With at most 960 positions, the missing mass is at most $960\cdot 2^{-36}<2^{-26}$. The implementation leaves a relative guard of $10^{-12}$ at the cutoff for the products. The theorem concerns exact arithmetic given the input marginals. Rounding, errors in the camera probabilities and dependence between real glyphs are outside its scope. A small feature error can change a close decision. This is why the experiment compares the complete selected interval, visual answer, original evidence and spelling for each question.

Eight declarations were checked with Lean 4.12 against [VisualRuns](../formal/ilm_theory/IlmTheory/VisualRuns.lean). This check is separate from the aggregate library audit. The exact recurrence, missed-mass bound and numerical agreement address different claims.
