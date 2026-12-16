# When is it safe to skip a visual comparison?

Two near-identical shapes can have different addresses. A tie between them leaves the local line reading intact. A unique winner can replace it. This makes the *whole set* of winning keys relevant, even in an interface that displays a single glyph.

The [experiment](../RadialSpacesLearning/evidence/stream-v1/ilm/model/atlas/desk/optical/protocol.md) tests a memory trade. The browser already has the 32 × 32 pictures. It can keep a short index and regenerate a few descriptors from those pictures on demand. As in the [VA-file of Weber, Schek and Blott](https://www.cs.utexas.edu/~grauman/courses/spring2007/395T/papers/weberetal1998.pdf), bounds from a compact description exclude unlikely matches. Here the full keys come from the same visual encoder that measures the request. No text label enters the comparison.

## A bound for each key

Let $x,y$ be the browser's two 64-dimensional binary32 descriptors for the crop and a pictured key. Round $x$ to $u=U/2^{14}$ and $y$ to $v=V/2^s$. Each key takes the largest shift $6\le s\le9$ for which its largest absolute coordinate times $2^s$ is at most 127. Round to nearest, taking half cases away from zero. With $A=\sum_i|U_i|$,

$$
 |x\cdot y-u\cdot v|
 \le \sum_i |x_i-u_i|\,|y_i|+\sum_i |u_i|\,|y_i-v_i|
 \le 9/2^{15}+A/2^{15+s}.
$$

The encoder requires a squared norm between 0.999 and 1.001 and an absolute sum no larger than 8.5. The extra half unit in the bound covers rounding of the norm check. Equivalently, Cauchy–Schwarz gives $\|y\|_1\le8\sqrt{1.001}$ for a vector within the stated exact norm limit.

The comparison to reproduce uses a sequential binary64 sum of binary32 products. Each product is exactly representable. The guards give component magnitudes below 1.01, and every partial sum has magnitude below 16. An allowance of $2^{-46}$ per addition covers the rounding, including at zero. Even 64 such contributions cost less than $2^{-30}$. The [kernel](../RadialSpacesLearning/radial/offline/recheck.cpp) therefore uses signed integer endpoints in units of $2^{-30}$,

$$
 Z=(U\cdot V)2^{16-s},\qquad
 R=9\cdot 2^{15}+A\,2^{15-s}+1.
$$

Each partial integer dot product fits a signed 32-bit lane by the bound $64\cdot 16549\cdot 127$. The scaled endpoints fit a signed 64-bit integer and convert exactly to binary64. This argument assumes ordinary IEEE arithmetic, an authentic register, and identical regeneration of a pictured key. It compares to the specified browser arithmetic. A different convolution implementation may move a sufficiently close pair.

## Search and ties

Measure a key with largest lower endpoint. Skip a key whose upper endpoint is strictly below that lower endpoint or strictly below an already observed score. Every omission has a measured witness that beats it. Conversely a maximizer among measured keys cannot lose to any omitted key. Both directions hold simultaneously for every key, including duplicates. Equality alone never permits exclusion.

The [executable fixtures](../RadialSpacesLearning/tests/recheck.cjs) include a query equal to the first key. Use $(\sqrt{1-t^2},t,0,\ldots,0)$ with $t=0.00195$ for the first and $t=0.0125$ for the second. The rounded comparison favours the second key. Rechecking returns the first. Adding a duplicate first key restores *two* winners and prevents a substitution. The [camera comparison](../RadialSpacesLearning/tests/test_recheck.py) also checks the original ink and descriptors on 129 ordered letters, two copies of an invented picture, and 37 separate crops that include transparency, thin strips and reversed ink.

The compact index requires 1,854,645 bytes versus 7,304,448 for the full descriptor array. The former also requires a 497,920-byte camera for comparison and reconstruction. The quoted array sizes exclude the original pictures, program, working memory and cache. This calculation says nothing about time, optical accuracy or language quality. A crowded neighbourhood could demand regeneration of the whole alphabet.

[Eleven scoped Lean results](../formal/ilm_theory/IlmTheory/OpticalScreen.lean) cover the perturbation, scales, rounding budget, integer ranges, winner set and storage arithmetic. The [axiom output](evidence/optical_screen/axioms.txt) is from Lean 4.12. The formal result takes descriptor and rounding bounds as hypotheses. It does not verify the compiler, encoder or browser.
