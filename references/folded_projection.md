# A channel budget for visual writing

[Lean proofs](../formal/ilm_theory/IlmTheory/FoldedProjection.lean) · [Axiom audit](evidence/folded_projection/axioms.txt) · [Teacher measurements](../RadialSpacesLearning/evidence/stream-v1/folded-writing/error.md)

A visual decoder uses a feed-forward map with a multiplicative gate. For a fixed input $x$ the update from channel $i$ is $c_i s_i u_i v_i$, where $u_i=a_i^\top x$, $v_i=b_i^\top x$ and $|s_i|\leq 1$. The implemented gate uses the sigmoid of $u_i$. Denote the discarded channels by $D$.

For nonnegative $p_i,q_i$ satisfying $p_iq_i\geq \|c_i\|^2$, the scalar inequality $2\|c_i\||u_i v_i|\leq p_i u_i^2+q_i v_i^2$ and the triangle inequality give

$$
\left\|\sum_{i\in D} c_i s_i u_i v_i\right\|
\leq x^\top M_D x,\qquad
M_D=\frac12\sum_{i\in D}\left(p_i a_i a_i^\top+q_i b_i b_i^\top\right).
$$

Applying the same inequality to the two input norms shows that each trace contribution is at least $m_i=\|a_i\|\|b_i\|\|c_i\|$. For nonzero rows equality is attained by $p_i=\|c_i\|\|b_i\|/\|a_i\|$ and $q_i=\|c_i\|\|a_i\|/\|b_i\|$. A channel with a zero row has zero contribution and can be omitted exactly. No such rows occurred in either measured map. At any fixed cardinality, exchanging a discarded unit of higher mass for one of lower mass reduces the sum. Thus removing the lowest products minimizes the trace over all such separable bounds. Any tie at the boundary costs the same.

For second moment $I/d$, the average bound is $\operatorname{tr}(M_D)/d$. This statement requires no independence between gates and inputs. In a fixed atypical direction the controlling quantity is the Rayleigh quotient of the omitted form. The trace minimum need not minimize the largest eigenvalue or the actual change in the output.

The local Lean 4.12 check covers eight statements including the omitted sum, trace inequality, attainment, finite isotropic average and joint choice of coefficients and subset. The audit is scoped to this module. The stored teacher channel ranks were checked separately with integer arithmetic. The floating-point spectrum, the decoder execution and downstream measurements lie outside the formal result.
