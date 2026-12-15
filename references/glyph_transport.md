# When an interval survives extra marks

A reader can preserve the location of a word and still return the wrong picture. The [photograph comparison](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/library/photographs/lines/context/boundaries/) tests that distinction using two optical readers and five learned interval selectors. The [proof](../formal/ilm_theory/IlmTheory/IntervalTransport.lean) concerns the location alone.

Suppose every original position has a distinct place, in order, in a longer sequence. Mapping the two endpoints embeds the original intervals in the larger set. This construction also covers a replacement that keeps its position. An interval containing the original endpoints may now include additional ink. Deletion of an endpoint can make the construction inapplicable.

Let $p$ be the distribution on original intervals, $q$ the new probabilities at their images, $s=\sum_i q_i\le1$. Assume a finite set, positive $q_i$ wherever $p_i>0$, and measure divergence in nats. The unnormalized cost is

$$D=\sum_i p_i\log(p_i/q_i)=D_{\mathrm{KL}}(p\Vert q/s)-\log s.$$

For $p=(1)$, assigning $s<1/2$ to its only image and $1-s$ to an outside alternative gives a conditional cost of zero and a wrong decision. Training against the full distribution retains the $-\log s$ penalty.

Applying $x\log(x/z)\ge x-z$ with $z=\sqrt{xy}$ and doubling gives $x\log(x/y)\ge(\sqrt{x}-\sqrt{y})^2+x-y$. At $x=0$ the inequality holds by continuity. Summing gives

$$D\ge\sum_i(\sqrt{p_i}-\sqrt{q_i})^2+1-s.$$

Write $a$ for the teacher's maximum and $b$ for the largest competing mass. If $2D<(\sqrt a-\sqrt b)^2$, the lifted winner strictly beats every original competitor. Any reversal or tie needs two square-root changes with sum of magnitudes at least the gap, hence sum of squares at least half its square. The same argument compares the winner with a coordinate of original mass zero and new mass $1-s$. Thus even the entire outside mass loses. The [ten declarations](evidence/glyph_transport/axioms.txt) were checked in a scoped Lean 4.12 run.

The [CPU replay](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/library/photographs/lines/context/boundaries/stability.json) used both distributions at temperature two before multiplying the loss. It checked the finite identities to tolerance $10^{-10}$. It observed mass residuals up to $1.06\times10^{-13}$ and divergence discrepancies up to $1.41\times10^{-14}$. The proof applies to exact probabilities. These numerical checks do not give interval bounds for the implementation.

For the transported selector, 168 of 344 eligible Predict readings and 376 of 554 Context readings met the sufficient condition. The teacher chose correctly but the returned picture was wrong in 23 and 32 of those certified cases. The two readers also shortened 424 and 214 of 768 streams. This result motivates training for missing marks and testing the actual returned ink.
