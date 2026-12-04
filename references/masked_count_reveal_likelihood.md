# Probability of a definition filled in a learned order

The writer chooses a length, then repeatedly selects a blank from the visible canvas and draws one word for that position. Selection can use the highest modal word probability at each blank, with leftmost ties, or always use the leftmost blank. The sampled word can change which position is selected next. Under either policy, a complete target has exactly one compatible sequence of draws. At each step select the position first, read the target word there, reveal it, and continue. Repainting those draws recovers the original canvas. Conversely, scoring the painted canvas recovers the same temporal draws. [Machine-checked inverse laws](../formal/ilm_theory/IlmTheory/MaskedReveal.lean)

For a target of length \(L\), let \(j_t\) be the position selected after revealing the preceding target words, and let \(C_t\) be the visible canvas at that step. Its exact sampling probability is

\[
 P(L)\prod_{t=1}^{L}P\bigl(y_{j_t}\mid C_t,j_t\bigr).
\]

The length-tagged sampler defines a normalized law over complete canvases. A target with zero length mass or an unsupported word has zero probability and infinite bit cost. The proof allows a normalized word law on a countable alphabet. The fitted motor uses a finite union of literal and source word surfaces. Its rule pools aliases before filling a position. Earlier results cover action aliases and irreversible commitments; the new proof establishes the unique adaptive reveal path and its normalized joint probability. [Scoped kernel audit](evidence/masked_count_reveal/scoped_axioms.txt) · [Earlier commitment proof](../formal/ilm_theory/IlmTheory/MaskedWord.lean) · [Prior alias theorem](../formal/span_list/GroundedInkLikelihood.lean)

The two policies can define different normalized laws even when they use identical local word tables. In the three-slot rational fixture, drawing the first word determines which of the other slots has higher confidence. The probability of *baa* is \(36/125\) with adaptive reveals and \(11/75\) with leftmost reveals. Both laws sum to one over all eight canvases. Greedy completion also need not maximize sequence probability. In a separate two-slot tree the greedy branch starts with probability \(3/5\), and its best continuation has probability \(3/5\), giving \(9/25\). The other branch gives \((2/5)(19/20)=19/50\) for one complete answer. [Exact enumeration](../scripts/check_masked_count_reveal.py) · [Exhaustive production fixture](../tests/test_masked_count_reveal_law.py)
