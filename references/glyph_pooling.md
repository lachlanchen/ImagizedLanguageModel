# What can a better predictor fix after several marks share a visual site?

[Lean proof](../formal/ilm_theory/IlmTheory/GlyphPooling.lean) · [Seven checked declarations](evidence/glyph_pooling/axioms.txt) · [Reader](../RadialSpacesLearning/equisymbol/pooled_reader.py) · [Training objective](../RadialSpacesLearning/evidence/stream-v1/pooled-reader/learning.md)

The reader lets several pictures share a prediction. With a perfect predictor, a site can still incur loss because it receives incompatible language targets. The loss permits a direct measurement of this conflict.

For one site let $w_i$ be the nonnegative mass contributed by mark $i$, equal to its training weight times its share at that site. Let $v_i$ be the unit teacher feature of every mark with positive weight. Ignore zero-weight marks. Write $m=\sum_i w_i$ and $r=\sum_i w_i v_i$. For any prediction $z$ with $\|z\|\le 1$,

$$
\sum_i w_i(1-\langle z,v_i\rangle)
=\underbrace{m-\|r\|}_{\text{conflict}}
+\underbrace{\|r\|-\langle z,r\rangle}_{\text{excess}}.
$$

Both terms are nonnegative. A predictor free to set its own direction at each site can remove all excess by pointing along $r$. If $r=0$ every feasible direction has the same cost. The first term can be computed without any prediction. Its relation to incompatible targets is exact, even for empty sites,

$$
2(m+\|r\|)(m-\|r\|)=
\sum_i\sum_j w_iw_j\|v_i-v_j\|^2 .
$$

Splitting a site with two partial sums $a,b$ saves exactly $\|a\|+\|b\|-\|a+b\|$ in the best achievable loss. For two marks of equal mass with identical features, the saving is zero. With opposite features it is the full mass. Distinct strokes alone cannot identify which groups need extra capacity.

There is also a limit on what a low prediction loss can prove about the grouping. Hold the forecasts fixed and keep the required home share. Putting the rest of one mark's mass at the allowed site with the best dot product can only lower or preserve its cost. This argument treats each row of shares independently. The deployed reader instead computes shares from pictures, has shared parameters and cannot inspect teacher targets at inference. Changing a share can change the later forecasts as well. For those reasons the mathematical result gives no license to replace the network with an assignment chosen from teacher targets, or to infer better reading from a low auxiliary cost. The [experiment](../RadialSpacesLearning/evidence/stream-v1/pooled-reader/protocol.md) measures both terms and tests the final answers separately.

The proof concerns real arithmetic. The implementation uses a norm floor, quantized targets, rounded drawing bytes and finite precision. [An independent numerical check](../RadialSpacesLearning/tests/test_pooled_learning.py) enumerates the permitted links, verifies the cost decomposition and checks the derivatives. The standalone Lean 4.12 audit imports [AnswerDirection](../formal/ilm_theory/IlmTheory/AnswerDirection.lean) and uses only the three standard axioms in the linked record.
