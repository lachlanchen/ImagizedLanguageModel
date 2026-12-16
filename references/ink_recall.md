# What can channel gains recover?

[Checked statements](../formal/ilm_theory/IlmTheory/InkRecall.lean) · [Scoped audit](evidence/ink_recall/axioms.txt) · [Checkpoint calculation](evidence/ink_recall/projection.json) · [Drawing experiment](../RadialSpacesLearning/evidence/stream-v1/drawing-again/protocol.md)

Learning to locate answers reduced the recurrent reader's accuracy at restoring missing marks from 52.32% to 41.49%. We asked whether 9,472 gains could undo the change to the linear maps that they can reach. The answer for the actual checkpoints is quantitative. **Even a separate optimal gain for each channel can remove only 1.9192% of the squared change to those maps.** The implication for design is to train against the desired visual behaviour. Matching the old weights is a poor objective here.

### Which coefficients can change?

For each of the four visual blocks, [multiplicative adaptation](https://arxiv.org/abs/2205.05638) scales the 512 key coordinates, 512 value coordinates and 1,344 hidden feed-forward products. The two middle blocks are used twice each. Scaling an output of a linear map amounts to multiplying its row. Scaling an input amounts to multiplying its column. The checked identities extend to arbitrary lists of block visits. They concern real arithmetic. A compiled product and two operations need not agree exactly in finite precision.

A key gain is attached before the rotary transformation. For a horizontal scale $a$, vertical scale $b$ and a rotation with sine $s$, exchanging these operations changes the first coordinate by $(a-b)vs$ at vertical input $v$. Even noiseless measurements would differ unless one of these factors vanishes.

### Computing the best possible match

Let $x$ be one row or column of the reader after adaptation and $y$ its earlier value. Put $A=x^\top x$, $B=y^\top y$, $C=x^\top y$. The error is
$$
 E(d)=B-2dC+d^2A.
$$
For $A>0$ the minimizer is $C/A$. The improvement from scale one is $(A-C)^2/A$. The optimal residual is $(AB-C^2)/A$. A nonzero two-coordinate minor rules out exact recovery. If a block were allowed separate optimal gains $a,b$ at its two visits with respective positive quadratic curvatures proportional to $p,q$, forcing a common gain would add the irreducible error $pq(a-b)^2/(p+q)$. The latter identity concerns quadratic errors. We make no assumption that the downstream language loss is quadratic.

[The audit](../scripts/audit_ink_recall.py) reads the two original checkpoints. For the twelve affected matrices it expands each stored binary32 number to an integer in units of $2^{-149}$. It computes dot products and determinants exactly. It rounds each rational improvement both down and up in units of $2^{-298}$ before summing. The total share lies between 0.019191534072 and 0.019191534073. All 9,472 vectors were nonzero and all had positive minimum error. A separate binary64 computation of the residual after applying the optimal gain to each vector agreed in all twelve matrices.

The comparison covers 4,849,664 coefficients. Each distinct block is counted once. It excludes the other layers and the drawing head, which the functional test refits. The result puts no ceiling on the number of correct pictures. Different coefficients can produce the same decisions on the inputs a reader actually sees.

### Reproduction

Run `python3 scripts/audit_ink_recall.py --root ../RadialSpacesLearning` with the fitted checkpoints and the published training records in that checkout. The source file was checked in Lean 4.12 with the repository's pinned Mathlib. All nine statements have a separate axiom audit. They are outside the earlier aggregate count.
