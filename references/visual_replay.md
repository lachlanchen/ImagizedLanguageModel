# How many visual decisions can a writer commit at once?

When a writer draws a glyph, the next decision sees the returned ink. When it copies an interval, the next decision also sees the interval width. In either case, even one mistaken feedback image can change the rest of the answer. The [single-request decoder](../RadialSpacesLearning/equisymbol/rapid.py) computes a tentative sequence of four steps on the device. It checks the results together and returns only the verified prefix. Here is the guarantee and its limit.

## Checking one drawing

Use the [partition law](glyph_law.md) with the learned root scores, including the group size offsets. Every member has a conditional log probability at most zero. Thus a group root score bounds every joint score in that group, with the root normalizer suppressed everywhere.

Take the strongest direct picture and the strongest member of each of the four groups with largest root scores, or all groups when there are fewer. Select the earliest bank address among tied maxima. Let $v$ be this score and $u$ the largest excluded root score. If $v>u$, every joint maximizer is present. If $v\leq u$, including equality, call the original solver on the saved hidden state. Tied group scores at the cutoff require no stable sort since any omitted group that can matter removes the certificate. Copying always calls the complete interval solver. A copy can return a new picture absent from the drawing bank.

## Checking a whole continuation

An ordinary step consumes a state and returns an observation and an optional next state. A termination can include a stop action. Width overflow can end the trace without displaying a mark. An observation can include the whole drawing and address. The runtime uses a source, a committed prefix, a cache, the number of remaining decisions and the remaining display width. Width accounting and stopping take place on the host in original order.

Suppose every approved tentative decision agrees with the ordinary decision. When that decision continues, suppose the provisional next state is the corresponding next state. Any other decision can lack approval. There is no assumption on the guesses following such a decision. At the first uncertified position, read the pre-decision state, solve the step, discard the remaining guesses and continue from the repaired state. At an end, ignore the remaining block. Induction on remaining length proves that even a partially consumed block returns the ordinary suffix. This allows an initial edited prefix whose marks did not come from the model.

The state may be projected onto its visible portion if this projection commutes with a complete step. For instance, in exact arithmetic a masked attention sum has only the valid prefix in both numerator and denominator. A newly accepted step writes its own key and value before subsequent steps can see either one. The buffers beyond it may therefore be ignored, under this projection condition. In the implementation rejected cache slots are also cleared.

## Work

Let $N$ be the number of examined decisions including a width rejection if present, $C$ the number of host inspections, $T$ the number of tentative steps and $R$ the number of full solver calls. Each inspection examines at least one result, launches at most four steps and ends at the first required repair. Each nonfinal inspection with fewer than four examined results must cost one repair. Hence

$$R\leq C\leq N\leq T\leq4C\leq N+3(R+1).$$

Without repairs $C=\lceil N/4\rceil$. For example, 81 examined decisions and three repairs permit between 21 and 23 block inspections. This count omits the work within a repair. It says nothing about a fourfold speedup. The candidate still runs a sequential model, computes some unnecessary steps, keeps static buffers and can fall back on every step.

## Evidence boundary

[VisualReplay.lean](../formal/ilm_theory/IlmTheory/VisualReplay.lean) proves the conditional trace equivalence, the cache projection result and the work bounds. It also gives a counterexample to unchecked acceptance. A [standalone Lean 4.12 audit](evidence/visual_replay/axioms.txt) covers these nine declarations. It does not verify GPU kernels. Padded attention and changed matrix sizes can alter floating-point decisions. The [registered measurement](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/replay/protocol.md) checks stopping, all verbs, copy intervals and actual pixels against ordinary singleton decoding. Log probability changes and differences from earlier batched replies have separate records. The [recount](../RadialSpacesLearning/research/glyph_law/replay/recount.py) checks the work bound on every replayed response.
