# How much visual information must a page retain?

[Formal derivation](../formal/ilm_theory/IlmTheory/OpenPage.lean) · [Axiom report](evidence/open_page/axioms.txt) · [Page implementation](../RadialSpacesLearning/equisymbol/open_page.py) · [Experiment](../RadialSpacesLearning/evidence/stream-v1/open-page/protocol.md)

A reader sees a blurred glyph. Its most likely reading is one character, but a later question contains another plausible reading. Reusing only the best transcript would conceal that second possibility. Keeping every optical probability would require an array the size of the alphabet at each page position. The camera already computes a smaller representation before the question arrives.

## Computing a later answer

Let $x$ denote the camera measurement at one non-gap position and let $z_i=s\,k_i^\top x$ be the score of glyph $i$. The fixed positive scale $s$ is included in the linear map $L$ with $(Lx)_i=z_i$. To answer a later question the reader needs the expected embedding of the page mark and the probabilities of the particular glyphs in that question. The [run calculation](visual_runs.md) then recovers the probability of overlapping matches. Gaps have a separate point mass.

Store $x$, the maximum $h$ and the denominator $Z=\sum_i\exp(z_i-h)$. The first pass also stores the expected embedding, optical decision and intact image. A request for glyph $j$ takes one inner product followed by $\exp(s\,k_j^\top x-h)/Z$. This expression is exact in real arithmetic for every $j$. Repeated query glyphs address the same probability. The calculation introduces no extra term into $Z$. Keeping the original pixels allows the reader to return an unseen form without inventing a spelling for it.

## A sharp bound for a linear summary

Fix any reference mark $a$. The probability ratio $p_i/p_a=\exp(z_i-z_a)$ determines every score difference. Two measurements therefore yield the same posterior precisely when their difference belongs to the kernel of $D:x\mapsto (z_i-z_a)_i$. For any linear storage map $S$ some decoder, even an unrestricted nonlinear one, can answer **every** posterior query exactly on the entire measurement space if and only if $\ker S\subseteq\ker D$. Necessity follows by considering the zero state. For sufficiency each attainable state may use any of its preimages.

Rank–nullity now gives $\operatorname{rank}(S)\ge\operatorname{rank}(D)$. Equality is attained by storing coordinates in a basis of the image of $D$. This characterizes linear summaries even when the keys have additional dependencies. The [integer minor check](../RadialSpacesLearning/research/open_page/rank.py) works on the binary16 key table as stored. Multiplication by $2^{24}$ clears every denominator, including those of subnormal values. A nonzero determinant modulo a prime witnesses independence over the reals.

The result concerns exact recovery of arbitrary class probabilities for all measurements. A discrete camera range, lower precision, a fixed question set, or selection of the best span alone can allow smaller summaries. The implementation stores nonlinear auxiliary quantities to reduce arithmetic on later questions. The bound does not count these arrays or the source pixels. Rounding, detector errors, finite context, and the language model can each change the actual answer. The experiment checks two different question orders against the full single-request computation and charges the first question for opening its page.

The eight declarations were checked separately in Lean 4.12. They are outside the aggregate library count.
