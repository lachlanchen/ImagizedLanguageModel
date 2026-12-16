# Predicting a change without predicting the next mark

A writer reads a question and has to forecast where its state will be eight decisions later. How much could it score without knowing the answer? This question matters for the [forecast experiment](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/future/protocol.md). Its predictor learns a direction of movement in a frozen teacher. A change can be easy to predict just because the starting point is visible.

## A geometric control

Let $x$ be the current teacher state and $y$ a later one. A predictor that always points back to the origin has inner product

$$
2\langle -x,y-x\rangle=\|y-x\|^2+\|x\|^2-\|y\|^2.
$$

If the two states have equal nonzero norms and differ, the cosine is $\|y-x\|/(2\|x\|)$. Perpendicular states give $1/\sqrt2$, and opposite states give one. The calculation assumes access to the teacher's starting direction. It gives a diagnostic comparator. The three learned predictors receive their own writer's state.

## What two possible endings can tell us

Keep the page and the starting history fixed. Feed eight true pictures to the teacher to obtain $y$. Substitute the opening of another reply to obtain $z$. Write $N(v)$ for normalization to unit length, with $N(0)=0$. Put $a=N(x)$, $b=N(y-z)$ and $u=N(p)$ for forecast $p$. Compare the residual forecast with the difference between the two endpoints,

$$
m=\langle u-\langle u,a\rangle a,b\rangle
=\langle u,b\rangle-\langle u,a\rangle\langle a,b\rangle.
$$

For a nonzero anchor, the residual is perpendicular to it. With all three directions nonzero,
$m^2\le 1-\langle u,a\rangle^2$. In particular, a forecast parallel or antiparallel to the anchor gets zero. Renormalizing the residual could amplify a rounding error in nearly parallel states. The measured quantity keeps its original magnitude.

Interchanging $y$ and $z$ reverses the sign. Therefore a finite set of observations that admits a permutation to their equal-weight reversed copies has mean zero. Adjacent bilingual examples need not have this symmetry. A source can suggest a topic, a length or a script. The [paired measurement](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/future/direction/protocol.md) asks whether the forecast favours a particular supplied opening on the same page. Only a separate free-writing test can tell whether the writer will emit it.

## Reproduction

[ForecastMargin.lean](../formal/ilm_theory/IlmTheory/ForecastMargin.lean) proves the real inner-product identities, total normalization at zero, the bound, reversal and conditional cancellation. All 16 declarations in the [scoped axiom audit](evidence/forecast_margin_proof/axioms.txt) use only the standard Lean axioms for propositional extensionality, choice and quotient soundness. Run this from the prepared Lean 4.12 project under `formal/ilm_theory`.

```sh
(cat IlmTheory/ForecastMargin.lean
 awk '/^theorem / {print "#print axioms IlmTheory.ForecastMargin."$2}' IlmTheory/ForecastMargin.lean
) | lake env lean -j1 --stdin
```
