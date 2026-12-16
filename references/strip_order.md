# Can the writer notice an edit inside a quotation?

The [earlier replay](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/replay/) changed the visible order of 44 strips. All 44 next decisions were unchanged. For a copied strip the writer received the first glyph image, the mean, the last and the width. The mean discarded the order of the interior. The source page, which has its own order-sensitive encoder, stayed fixed in this test.

The [alternative](../RadialSpacesLearning/equisymbol/tilt.py) preserves the endpoints and width. It changes the mean with no new learned weight or extra decoding step. Use it separately from previously evaluated models. Its [evaluation plan](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/tilt/protocol.md) tests whether a change in the recurrent input reaches a decision.

## Linear weighting

Fix one pixel. Each observed strip has normalized intensities in $[0,1]$. With $n=d+3$ images and $d\ge1$, index the $d+1$ interior images from $0$ to $d$, writing their intensities as $x_j$. Keep both endpoint weights at one. Replace the other unit weights with

$$
w_j=1+\frac{2j-d}{4d}.
$$

For strips of width one, two or three use the original rule. The weights sum to $n$ and range from $3/4$ to $5/4$. Dividing by $n$ therefore gives a convex average. The coordinate changes by at most $1/16$. To see this, sum the positive coefficients $2j-d$. Taking $k=\lfloor d/2\rfloor+1$ gives $k(d+1-k)\le d(d+3)/4$. Complementing all intensities proves the other direction. At width four, a white and a black middle pixel attain the bound.

For $i<j$, interchanging these two images changes the new mean coordinate by

$$
\frac{(j-i)(x_i-x_j)}{2dn}.
$$

Every swap of distinct byte images therefore changes at least one coordinate in real arithmetic. For any equally bounded scalar weights, sort the interior values. Their $d$ gaps sum to at most $1/2$, so the smallest pairwise separation cannot exceed $1/(2d)$. This ramp attains that value and keeps physical order. The ordering of the ramp is a design choice. Both orientations have the same guarantee.

## Numerical range

In [the implementation](../RadialSpacesLearning/equisymbol/tilt.py) two integer prefix sums store totals and first moments. For an interval with endpoints $u,v$, the extra numerator is the sum of $(2r-u-v)X_r$ over $u<r<v$, with $X_r$ the original byte. The absolute positions cancel. Selecting any interval needs constant work in its length after those sums. There is extra storage for the two tables.

The long-strip numerator before division is $4d\sum X_r+\sum (2r-u-v)X_r$, where only the second sum omits endpoints. For $n\le4096$ the sums and products fit signed 64-bit integers and are exactly convertible to binary64. The denominator is $255\cdot 4dn$. Under round-to-nearest, division to binary64 followed by conversion to binary32 has absolute error at most $2^{-53}+2^{-25}$ on this range. That sum is below $1/33500000$. A one-byte change between swapped values separates two responses by at least $1/(510dn)$. Up through $n=182$ this exceeds twice the error bound.

The formal proof assumes an error bound on each computed scalar. It checks the separation and the error budget arithmetically. It does not certify the implementation of floating point on any backend. A [test](../RadialSpacesLearning/tests/test_ilm_tilt.py) checks a one-level swap at every covered width and exhibits a hidden swap at width 4,096.

## What remains invisible

The four interior byte values $(0,3,0,1)$ have the same mean and first moment as their reversal. With unchanged endpoints the input to the writer is identical even with exact arithmetic. A second loss occurs before summarizing. Different original drawings can map to the same 16 by 16 view. Finally, a changed recurrent input can leave all greedy outputs unchanged. None of the guarantees implies a gain in language accuracy.

## Verification

Fourteen public results were checked in the [isolated Lean module](../formal/ilm_theory/IlmTheory/StripOrder.lean) under Lean 4.12.0. The [axiom report](evidence/strip_order/axioms.txt) belongs to this module alone.

```sh
cd formal/ilm_theory
file=IlmTheory/StripOrder.lean
(cat "$file"
 echo
 awk '/^theorem / {print "#print axioms IlmTheory.StripOrder."$2}' "$file"
) | lake env lean -j1 --stdin | cmp - ../../references/evidence/strip_order/axioms.txt
```
