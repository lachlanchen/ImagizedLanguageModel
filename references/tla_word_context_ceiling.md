# When context can disambiguate a pictured word

Two attested lemma IDs for the same Egyptian word image qualify it for the ambiguity stratum. An accuracy gain requires something more specific. For a strictly higher attainable score, **no one available label can be optimal in every observed context cell**. Different choices among tied labels can make a reader sensitive to context even when a single label already attains the same score. [Assessment protocol](tla_word_reading_assessment_protocol.md) · [Lean proofs](../formal/ilm_theory/IlmTheory/ContextReading.lean)

## Attainable and measured gains

Fix one pictured word, one scoring field and one set of eligible occurrences. Let \(n_{cy}\) count the occurrences in observable context \(c\) for which an available FIT output \(y\) earns credit. The registered reader uses the two nearest nonempty word images on either side, their boundary or sign features and the fixed focal image. Different complete lines can expose identical features. For lemma scoring, use the winner after summing probability over tuples with the same lemma ID. The joint tuple winner has a separate score. [Reader specification](tla_contextual_reading_protocol.md)

The best word-only reader earns \(W=\max_y\sum_c n_{cy}\). A reader free to choose a label separately in every cell can earn \(C=\sum_c\max_y n_{cy}\). For any pooled winner \(y_*\), the exact gain is

\[
C-W=\sum_c\big(\max_y n_{cy}-n_{c y_*}\big).
\]

Every term is nonnegative. Equality holds precisely when the cell-optimal sets share a label. The intersection must be checked across all cells. For example, the winner sets {A, B}, {B, C} and {A, C} intersect pairwise but have no common winner. Zero-count cells, where every label ties, impose no constraint. If a scored occurrence has a supplied gold ID that the word's FIT inventory cannot emit, it remains in the denominator and contributes zero to every label's count. An unseen word with abstention as its sole action has zero attainable hits. A missing edition annotation is outside this field's correctness denominator. Availability and coverage retain their separate denominators. The earlier graph result proves that the cell ceiling is attainable by an unrestricted lookup on this roster. [Graph theory](../formal/ilm_theory/IlmTheory/Graph.lean)

On fresh rows let \(F\) be the hit count for the actual fixed focal-only output and \(H\) the fitted contextual reader's hits. Their signed gain is \(H-F=(C-W)+(W-F)-(C-H)\). The final two terms measure how far each fitted arm falls short of its own attainable score. A better choice of constant label can improve measured accuracy even with zero attainable refinement gain. Conversely, a reader can miss an available gain by choosing poorly within cells.

For the registered equal-source comparison, give each eligible position on a line of \(m\) eligible positions weight \(1/m\), with a common normalization across lines. Use those weights on the common comparison subset before dividing by focal form. The same equality test follows by multiplying by a common denominator and replicating each position its integer weight. This argument also applies to other fixed rational row weights. The identities cannot supply the paired estimates or uncertainty intervals on new components.

## What an exchange can measure

A four-occurrence construction uses one word image, four distinct lines and two observable contexts. The table counts exact labels.

| Context | Label A | Label B | Reader |
| --- | ---: | ---: | --- |
| First | 1 | 1 | A |
| Second | 0 | 2 | B |

The word-only answer B scores 3/4. The illustrated contextual reader also scores 3/4, which is its ceiling. Arrange the four distinct lines in alternating context order. The next same-form donor then exposes the other context every time. The exchanged reader scores 1/4. Its two lost credits diagnose dependence on context even though the attainable improvement over a word-only decision is zero. The kernel checks all four scores, including both ceilings. The actual source-only rule uses the next occurrence on a different complete pictured line, which can be in the same component. For the registered postfreeze pairs with different gold labels, a constant output can hit at most one member. Those pairs and the source-only cyclic donors condition on different information. [Paired ceiling](../formal/ilm_theory/IlmTheory/ScopePairs.lean)

For a fixed reader, count the intact hits for which at least one permitted donor makes the reader wrong. Call that count \(V\). Changing at most \(k\) occurrences can destroy at most \(\min(k,V)\) hits. This bound is sharp when replacements may be chosen independently per occurrence. Choose that many vulnerable hits, use a damaging donor for each, and keep all other contexts intact. The construction makes no repairs. A prescribed cyclic exchange may lose fewer hits or repair previous errors. A different complete line that yields the same emitted label cannot destroy a hit. The bound counts occurrences; an error on a short line can have greater weight in equal-source accuracy.

A separate arithmetic check enumerated all 19,683 three-context, three-label tables with each count equal to zero, one or two. The refinement gain was positive in 12,072 and zero in 7,611. In 162 positive-gain tables every pair of cells shared a maximizing label. None of those tables had a winner common to all three. The seven Lean results and this enumeration use synthetic or abstract rows throughout. Predictive performance belongs to the registered comparison of frozen contextual, focal-only, majority and exchanged outputs on the same eligible rows.

The complete Lean 4.12 build and axiom audit verified 980 distinct umbrella theorems in 72 modules and nine additional standalone theorems. The preceding audit is an exact byte prefix. Only propositional extensionality, classical choice and quotient soundness occur in the full report. [Kernel audit](evidence/ilm_theory_axioms.txt) · [Proof graph](evidence/dynamics/lean_graph.json)
