# When can a feature prediction rescue an answer?

The [visual answer reader](../RadialSpacesLearning/evidence/stream-v1/answer-prediction/protocol.md) predicts two directions from the page and its question. It uses the actual local features of a candidate's first and last marks to score it. A poor answer can have two very different causes. The predicted features may be inaccurate, or the rest of the model may favor a rival so strongly that even a perfect predictor would fail.

Fix the local keys and all contextual, pair and length scores. For a proposed answer and a rival, let \(m\) be their score difference without visual agreement and let \(a,b\) be proposed minus rival keys at their two ends. For predicted directions \(p,q\) of norm at most one, the answer's lead is

\[
m + 4\bigl(\langle p,a\rangle+\langle q,b\rangle\bigr).
\]

The [Lean development](../formal/ilm_theory/IlmTheory/AnswerDirection.lean) checks eight statements over real inner product spaces. The [scoped kernel output](evidence/answer_direction/axioms.txt) lists their dependencies. The argument applies to all keys, including equal keys at repeated drawings.

## What to measure

1. **A sharp threshold for changing the winner.** A candidate wins strictly for every admissible pair of directions precisely when its base lead over *each* rival exceeds \(4(\lVert a\rVert+\lVert b\rVert)\). The lower endpoint is attainable by pointing separately against the two differences. An equal endpoint gives zero contribution. This is tighter than using an upper bound of 16 everywhere. Equality matters because ties have a fixed address order.
2. **Ideal local prediction.** If all four keys have norm one, using the proposed keys themselves as predictions gives a lead of \(m+2(\lVert a\rVert^2+\lVert b\rVert^2)\). Directions within errors \(r,s\) of that pair lose at most \(4(r\lVert a\rVert+s\lVert b\rVert)\). A large residual error at one end may be harmless when the two intervals share that end.
3. **An impossibility test.** Take nonnegative weights on any set of rivals. If
   \[
   \sum_i w_i m_i+4\left(\left\lVert\sum_i w_i a_i\right\rVert+
                              \left\lVert\sum_i w_i b_i\right\rVert\right)<0,
   \]
   some rival must beat the proposal for every pair of predictions. The same two directions have to work against every rival. A set of rivals with contrasting keys can rule out a solution even when each could be beaten separately. Apply the test to **every** acceptable occurrence before ruling out an answer.

A positive test means training only the two predictions cannot fix that example with the current fields and score scale. It does not constrain a fresh joint training run. Failure to find a witness is inconclusive. The perfect-key calculation is a diagnostic using accepted locations. It cannot select a deployed answer. A changed output after removing agreement and a gain from training on correct targets answer different questions.

The proof concerns real scores and predictions in two unit balls. The numerical audit treats the stored binary32 base scores and local keys as exact coefficient data when certifying exclusions. Round-off in a particular neural implementation remains a separate issue.
