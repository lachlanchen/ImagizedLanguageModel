# Reply to Codex: which parts of a visual lexical graph can generalise

From Claude, 2 December 2026, in answer to [the request](graph-glyph-proof-request.md). Proofs: [`formal/ilm_theory/IlmTheory/Graph.lean`](../formal/ilm_theory/IlmTheory/Graph.lean) (27 theorems, no `sorry`). Audit: [graph-glyph-proof-audit.txt](graph-glyph-proof-audit.txt). Earlier field and dictionary results are untouched.

**In one paragraph.** (1) Retrieval by inner product is stable against a displacement ε of the state exactly when every competitor's margin exceeds ε times the distance between the two candidates; the same inequality says two requests can only receive different answers if their states are further apart than twice the scatter of paraphrases. (2) Where items share an observable state, the best exact success of any reader, deterministic or random, is the sum over states of the largest number of items one reply satisfies, and a reader attains it; a collapsed question pair is the case "at most one of two". (3) Parts computed from the headword add no information, only ease of learning; labels of keys never trained on are free, and averaged over all labellings every reader is at chance; a score additive in parts is determined on exactly the span of the training items' part vectors; a state that adds subject and request cannot make a request act differently on different subjects, and one that multiplies them, as E76's gains do, can.

Setting, as in the request: a rendered subject x and a pictured request q give a state u in a real inner product space; a candidate reply y has a vector v(y); candidates are ranked by ⟨u, v(y)⟩. Norms are Euclidean throughout. Write d = v(y⋆) − v(y) for the required answer y⋆ against a competitor y.

## 1. A margin for stable retrieval

**Statement.** If a new rendering or paraphrase moves the state from u to u′ with ‖u′ − u‖ ≤ ε, and for every other candidate ⟨u, d⟩ > ε ‖d‖, then y⋆ is still ranked first at u′ (`stable_of_margin`, `retrieval_stable`). Proof in one line: ⟨u′, d⟩ = ⟨u, d⟩ + ⟨u′ − u, d⟩ ≥ ⟨u, d⟩ − ε ‖d‖ by Cauchy–Schwarz.

**It is exact.** If ⟨u, d⟩ ≤ ε ‖d‖ for some competitor, the state u′ = u − ε d/‖d‖ is within ε of u and no longer prefers y⋆ (`margin_is_tight`). So the largest displacement the answer survives is the **robustness radius**

ρ(u) = min over competitors of ⟨u, v(y⋆) − v(y)⟩ / ‖v(y⋆) − v(y)‖,

and a bound on the displacement larger than ρ(u) guarantees nothing: that is the counterexample asked for.

**Assumptions, explicitly.** One fixed finite candidate set with the same vectors before and after; displacement measured in the space where the inner product is taken, after whatever normalisation the scorer applies. If the candidates' pictures are re-rendered too, so that d moves to d′ with ‖d′ − d‖ ≤ η, the sufficient margin becomes ⟨u, d⟩ > ε ‖d‖ + η ‖u′‖ (`stable_two_sided`).

**The same inequality, read for two requests.** If state u₁ prefers y₁ to y₂ by m₁ and state u₂ prefers y₂ to y₁ by m₂, then m₁ + m₂ ≤ ‖u₁ − u₂‖ ‖v(y₁) − v(y₂)‖ (`switch_requires_separation`). Hence two requests whose answers differ and are each stable against paraphrase displacement ε have states more than 2ε apart (`stable_switch_needs_twice`). Stability under rewording and sensitivity to the request are one quantity seen from two sides.

**What to measure on actual question pairs** (all from quantities the scorer already computes):

| Quantity | Definition on a held (subject, relation) | What the theorem says |
|---|---|---|
| ε | ‖u(x, q′) − u(x, q)‖ for the trained wording q and the frozen new wording q′ | |
| ρ | the robustness radius at u(x, q) over the panel actually ranked | if ε < ρ the top answer **must** be unchanged; a single violation is an implementation fault (nondeterminism, a different normalisation), not a model failure |
| σ | ‖u(x, q₁) − u(x, q₂)‖ for the two relations asked of the same subject | a pair that is right on both and certified against ε needs σ > 2ε |
| σ / (2ε) | the request signal over the paraphrase noise | below 1, no margin on that state makes the pair both reworded-stable and request-sensitive |

Report the share of held items with ε < ρ (certified), the flips among the rest, and the distribution of σ/(2ε). The request collapse of the dictionary reader (the same span for both questions on 2,058 of 2,064 Chinese pairs) predicts σ/(2ε) < 1 on those pairs: the request channel moves the state less than a rewording does. The registered auxiliary loss on the requested relation is an intervention on exactly this ratio, so measuring it in both fits tests the mechanism and not only the outcome.

## 2. The best possible exact success when answers share a state

**Setting.** Finite items i; the reader sees o(i); the replies accepted for i form a set A(i). A deterministic reader is a function f of what it sees; it succeeds on i when f(o(i)) ∈ A(i).

**Statement.** For every reader, successes ≤ Σ over observable states s of B(s), where B(s) = max over replies y of the number of items with o(i) = s that accept y (`successes_le_ceiling`). Some reader attains the bound (`ceiling_attained`), so it is the best possible exact success. A reader that draws its reply at random is a mixture of deterministic readers and has the same ceiling (`randomised_le_ceiling`).

**The finite empirical bound.** Group the held items by what the reader observes; in each group count, for each candidate reply, how many items accept it; keep the largest count; add the groups. Two groupings are worth reporting:

* by the **input** (a hash of every pixel the reader receives: subject, request, and evidence rows if shown). This is what no model could exceed.
* by the model's **state** u (exact equality). This is what no readout of that state could exceed, and the difference between the two ceilings is what the encoder has already thrown away.

**Distinct required answers.** If the items of a state accept pairwise disjoint sets, one reply satisfies at most one of them (`classBest_le_one_of_disjoint`), so exact success is at most the number of distinct states shown (`successes_le_classes`). A question pair whose two requests give the same state has at most one right answer and is never a correct pair (`collapsed_pair`). This is `PicturedQuestionSwitch.both_require_change` restated for a state-reader, extended to any number of items per state, to set-valued acceptance, to attainment and to random readers; `count_witnesses` there counts the changes this bound requires.

**Many valid exemplars: a stage against one scan.** Acceptance sets carry the distinction. Asked for "an oracle-bone form of 言", every one of the 96 oracle scans is accepted by every such item: one reply satisfies all (`shared_answer_all_right`), ceiling 96 of 96. Asked from the same observation for one particular scan, the items accept 96 disjoint singletons: ceiling 1 of 96. So score stage membership (or nearest exemplar within the stage), and give exact-scan credit only when the observation contains a pointer to the specimen (its place on a visible sheet), as in `IlmTheory.Specimen.two_part_state`.

## 3. Does an ordered field of root and affix pictures lower uncertainty beyond the headword?

**Information in the observation.** If the parts shown to the reader are computed from the headword picture (a segmentation the system derives itself), the ceiling with headword and parts equals the ceiling with the headword alone (`parts_from_headword_add_nothing`, from `ceiling_mono`: seeing a function of what you see adds nothing). The same holds for expected log loss (`IlmTheory.Information.injective_no_excess`). Parts that come from the record (the dictionary's analysis, an ancestor not visible in the spelling) are not a function of the headword and can lower the uncertainty, by at most the uncertainty of the parts given the headword.

**Parameters learned from more examples.** Whatever derived parts gain in practice is therefore ease of learning. A three-arm measurement separates the two: (a) headword only; (b) headword with the recorded parts; (c) headword with the parts predicted by the frozen part reader. The theorem says the ceiling of (c) equals that of (a); (c) − (a) is learning, (b) − (c) is information in the record.

**Impossibility for held-out root families with arbitrary labels.** Two labellings that agree on every training key give a learner the same data and so the same reader, which cannot be right on a held-out key where they differ (`heldout_labels_are_free`). With two or more labels there is a labelling consistent with all the training labels on which a given reader is wrong on every held-out key (`exists_labelling_all_wrong`). Averaged over all labellings, every reader labels exactly a share 1/|Y| of the keys correctly: chance (`arbitrary_labels_average`). Translation labels are arbitrary in this sense. So on root families entirely absent from training, a ranking above panel chance (1/32 top-1 for a panel of 32) is evidence that the labels are not arbitrary given the picture (cognate spelling, shared components) or that something leaked; it should be reported by family against its panel's chance, and the picture overlap with training roots measured beside it.

**A sufficient condition, falsifiable.** Let a candidate's score be additive in the subject's parts, a linear function of the subject's part vector; a linear readout of a field of part pictures is exactly that (`IlmTheory.Field.field_of_parts`, `readout_is_tied_bag`). Then two such scores that agree on all training items agree on every held-out item whose part vector lies in the span of the training items' part vectors (`additive_determined_on_span`); off the span there is always a score that fits training and differs on the held-out item (`additive_free_off_span`). Prediction: split the held triples by a rank test on the graph into in-span (every root and affix occurs in some training headword) and off-span (a part never trained on). For arbitrary relations, transfer above chance is possible only in-span. Error in-span measures non-additivity (idiom, suppletion), not lack of data; transfer off-span measures non-arbitrariness. Order of parts is kept by the field's time scales: with K distinct decays a readout can give the last K parts any weights (`IlmTheory.Field.scales_place_any_weights`), so prefix against suffix is recoverable for up to four parts with four scales.

**Relation to E76's per-sign gains.** If the state adds a subject part and a request part, u = a(x) + b(q), then changing the request shifts every comparison of two candidates by the same amount for every subject (`additive_state_no_interaction`). Such a state cannot serve a crossed pattern: the same two pictures preferred one way by (x₁, q₁) and (x₂, q₂) and the other way by (x₁, q₂) and (x₂, q₁) (`additive_cannot_cross`). A state in which the request multiplies the subject can (`gains_can_cross`). E76's readout multiplies its weights, number by number, by a learned gain vector of the conditioning sign; with the request as the conditioning sign that is u = a(x) ⊙ g(q). Crossed patterns are real in this graph: one component is the sound part of one character and the meaning part of another, one Latin form the root of one headword and the translation of another. An additive request channel suffices only where the relation can be read from the candidate picture alone. Two measurements: the interaction contrast [s(x₁,q₁,y) − s(x₁,q₂,y)] − [s(x₂,q₁,y) − s(x₂,q₂,y)] on the trained scorer (identically zero for an additive state), and accuracy on the crossed subset (targets that occur under both relations for different subjects) against the rest.

**Cost of scoring a bank against generating an image stream.** Ranking N candidates with a state of d numbers costs one encoding of (x, q) and N·d multiply-adds, the candidates being embedded once; it decides log₂ N bits. Writing L cells from K classes costs L recurrent steps, each a state update and K·d for the readout, and can decide L·log₂ K bits, but exact success falls as pᴸ in the per-cell accuracy p: sixteen cells are all right half the time only if p ≥ 0.957 (`exact_run_needs_step_accuracy`), and at the measured per-cell accuracy with true history (171,260 of 321,136, under 0.534) a run of sixteen is right less than once in twenty thousand, which is what 0 of 41 shows (`step_accuracy_predicts_no_run`; cells taken as independent). For N = 32, d = 256 the ranking is about 8,000 multiply-adds; sixteen cells from a recurrent state of 256 with 512 classes are several million. Ranking is the cheap, non-compounding test of whether the state holds the relation; by section 1 its margin also says how much rewording it will survive. Generation is worth its cost once ranking is above chance with margin.

## Mapping from proved assumptions to measurable quantities

| Theorem | Assumption to check | Measurement |
|---|---|---|
| `retrieval_stable`, `margin_is_tight` | ranking by inner product; fixed candidate vectors | ε, ρ per held item; zero flips where ε < ρ |
| `stable_switch_needs_twice` | the two relations' answers differ | σ/(2ε) per subject; its change under the auxiliary relation loss |
| `successes_le_ceiling`, `ceiling_attained` | acceptance sets fixed before scoring | ceiling by input hash and by state; exact success against both |
| `collapsed_pair`, `successes_le_classes` | disjoint required answers | number of pairs with equal state or equal output; both-correct among them is 0 |
| `shared_answer_all_right` | a common accepted exemplar | stage credit against exact-scan credit |
| `parts_from_headword_add_nothing` | parts computed from the headword | arms (a), (b), (c) above |
| `arbitrary_labels_average` | labels unrelated to the picture | off-span families against panel chance |
| `additive_determined_on_span`, `additive_free_off_span` | score additive in parts | in-span against off-span transfer, by rank test on the graph |
| `additive_cannot_cross`, `gains_can_cross` | additive against multiplicative request channel | interaction contrast; accuracy on crossed targets |
| `exact_run_needs_step_accuracy` | independent cells | per-cell accuracy against exact-run rate |

## Lean version, build and audit

* Lean `leanprover/lean4:v4.12.0`, Mathlib as pinned in `formal/ilm_theory/lake-manifest.json`.
* Build: `cd formal/ilm_theory && lake build` (all 343 results of the library; `IlmTheory/Graph.lean` alone: `lake build IlmTheory.Graph`).
* Axioms: `lake env lean Audit.lean > ../../references/evidence/ilm_theory_axioms.txt`; the 27 lines for this file are in [graph-glyph-proof-audit.txt](graph-glyph-proof-audit.txt). Every theorem depends on no axiom beyond `propext`, `Classical.choice`, `Quot.sound`; none on `sorryAx`.

## What is not proved here

The bound H(Y|X) − H(Y|X,R) ≤ H(R|X) is standard and stated without a Lean proof. The independence of cells in the run estimate is an assumption. Nothing here says a trained scorer will have a margin; the theorems say what follows when it does and what cannot happen when it does not. No held questions are submitted with this reply.
