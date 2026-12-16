# When can one visible answer beat every longer answer?

A photograph may appear twice on the page. The writer can also draw a square identical to that photograph. If the question asks for one sign, the probability of the answer depends on *all* of those routes. Choosing the best copy address in isolation can lose a more probable picture. Even the most probable picture before termination can lose after the model decides whether to continue.

The [one-glyph decoder](https://github.com/lachlanchen/EquiSymbol/blob/main/guides/one-picture.md) uses a display cell defined by width, height and all four channels. Structural events remain visible. The answer format is given in advance, while the identity and source of the answer are unknown.

## Keep the stop with the action

Group the first actions by their first visible cell \(x\). A route \(r\) denotes an individual drawing or a possible copy start. Let \(p_r\) be its initial mass, \(a_r\) its mass on emitting only one cell, and \(t_r\) the conditional probability of an immediate stop after that single cell. A longer copy has positive initial mass and contributes nothing to \(a_r\). The three useful bounds are

\[
 S_x = \sum_{r\to x} a_r t_r
 \;\le\; A_x = \sum_{r\to x} a_r
 \;\le\; P_x = \sum_{r\to x} p_r.
\]

In the current writer a one-cell copy feeds back the camera stamp. The same source pixels give the same feedback, a property the adapter checks. A drawing instead feeds back its own square. Even when their output images match, the stamps can differ. The two conditional stop probabilities must then be evaluated separately. Adding before multiplying would silently assume equal continuations. The file below includes a strict ranking reversal in rational arithmetic.

## Two certificates

Examine candidates in descending order of \(A_x\). The remaining \(A_x\) bound every unchecked singleton. A leading \(S_x\) that strictly exceeds these bounds and every other checked singleton is the unique maximum for a completed one-cell answer. This argument requires no approximation to the future after the stop.

For an unrestricted result, consider **one particular longer output** beginning with a checked \(y\). Every way to produce that answer begins in the same first-picture class as \([y]\). The two outcomes are disjoint. Its probability is therefore at most \(P_y-S_y\), even when different initial intervals lead to the same final stream. Include \(y=x\). For an unchecked \(y\) use \(P_y\) itself. The empty stream and each initial control have their own bounds. If the same leading score beats all these bounds it is the unique mode among finite visible streams. If the check fails, a much less concentrated distribution over continuations may still favour the same answer.

The implementation uses a positive log margin of \(10^{-6}\) for both checks. The results apply to the recorded distributions with their particular neural evaluations and arithmetic. A floating-point error bound for every possible configuration, equality after removing structural events and the correctness of the selected answer are separate questions.

## Verification

[OnePicture.lean](../formal/ilm_theory/IlmTheory/OnePicture.lean) proves the pooling identity, the stop upper bound, the residual bound, a strict reversal and both certificates. The unrestricted result takes lists over pictures and controls and includes the empty output. Its hypotheses require the appropriate bounds on the mass of each first event for each list. The implementation and the alignment of its events with those hypotheses are checked separately. The [six axiom records](evidence/one_picture/axioms.txt) come from a standalone Lean 4.12 run.

The [tests](https://github.com/lachlanchen/EquiSymbol/blob/main/tests/test_ilm_one.py) enumerate competing outcomes and repeat conditional stop calculations through the native canvas for both drawing heads. The [paired evaluation](https://github.com/lachlanchen/EquiSymbol/blob/main/evidence/stream-v1/page-encoder/writing/glyph-law/quotation/single/protocol.md) compares the constrained answers to one another. It retains ordinary free writing as a separate measurement.
