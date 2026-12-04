# When does a pictured usage retain the translation’s preferred gloss?

Consider two uses of one Chinese headword with English gloss vectors $a,b$. For the first usage the attached gloss is $a$, and for the second it is $b$. The registered teacher probe L2-normalizes the vectors, scores each query against both glosses by dot product, and requires a strictly positive own-minus-other margin on each usage for pair credit. This comparison can also be applied to a pictured query represented in the same coordinates with the same candidate vectors. [Measurement protocol](bilingual_sentence_supervision_protocol.md) · [Teacher scorer](../scripts/etym/probe_bilingual_sentence_teacher.py)

Let $d=a-b$, let $u_i$ represent the English translation, and let $v_i$ represent its pictured Chinese usage. The translation margins are $m_1=\langle u_1,d\rangle$ and $m_2=-\langle u_2,d\rangle$. Write $e_i=\langle v_i-u_i,d\rangle$. The margins on the pictured queries are **$m_1+e_1$ and $m_2-e_2$**. Both gloss choices succeed exactly when $e_1>-m_1$ and $e_2<m_2$. Measuring these two signed errors reveals which usage lost its advantage. One large positive margin can accompany a wrong choice on the other usage. [Paired transfer and exact sign conditions](../formal/ilm_theory/IlmTheory/GlossTransfer.lean)

A sufficient condition for both correct choices is $\|v_i-u_i\|\,\|d\|<m_i$ on each usage. This reuses the existing single-query stability result. For $d\ne0$, the nearest tie to a query $u$ in the ambient inner-product space is attained at

$$
u_* = u-\frac{\langle u,d\rangle}{\|d\|^2}d,\qquad
\|u_*-u\|=\frac{|\langle u,d\rangle|}{\|d\|}.
$$

Thus the strict inequality matters. The projection can have norm below one or even be zero. Restricting queries to unit vectors or to actual encoder outputs can increase the distance to an attainable tie. Identical candidate vectors tie for every query. [Single-query stability](../formal/ilm_theory/IlmTheory/Graph.lean) · [Projection and distance proof](../formal/ilm_theory/IlmTheory/GlossTransfer.lean)

Synthetic checks exercise both signs, all four paired correctness outcomes, and the released teacher scorer’s treatment of a tie with a positive total assignment margin. The proofs assume neither a measured teacher margin nor a bound on the optical displacement. A guarantee for choosing between two supplied glosses says nothing about the wording, stopping, or meaning of an independently written definition. [Numeric checks](../tests/test_gloss_transfer_margin.py) · [Kernel audit](evidence/ilm_theory_axioms.txt)
