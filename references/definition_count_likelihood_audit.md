# What probability does the definition count writer assign to a word?

The writer first chooses an action from its interpolated global and affix-specific counts. An action can emit a literal word, copy the head or base, refer to a position in the pictured gloss, or end the definition. At each prefix the model removes unavailable addresses and renormalizes. Let \(V\) be the remaining action mass and \(C(w)\) the mass of valid actions that paint word \(w\). Then its complete word probability is

\[
 P(w)=\frac{63}{64}\frac{C(w)}{V}
       +\frac1{64}e(1-e)^{|w|-1}\prod_i p(w_i).
\]

Here \(e\) is the learned end-of-word probability, and \(p\) is the add-one glyph distribution over 94 printable nonspace cells. The open process emits a nonempty word. EOS belongs to the counted branch alone and has probability \((63/64)C(\mathrm{EOS})/V\). [Production model](../ilm/definition_count.py) · [Registered estimator](definition_count_writer_protocol.md)

Summing over all words of length \(k\) removes the glyph product because the glyph probabilities sum to one. The open branch's probability beyond length \(L\) is exactly \((1-e)^L/64\). Every longer word has less open probability than the most probable single glyph. To find a global mode, compare EOS, every word with counted mass and a top glyph. Ties favor EOS, then the lowest native word key. The audit also checks an exact tie where adding open probability brings two pooled word aliases level with EOS at \(101/256\). [Rational fixtures](../scripts/check_definition_count_paths.py)

After an emitted word, its visible surface determines both the canonical role and the next gloss pointer. All positive latent paths spelling the same prefix therefore reach the same state. This lets the writer multiply summed surface probabilities and include one final EOS for an entire definition. In a fixture with repeated gloss positions, literal/copy aliases and an open-only word, all 42 compatible paths sum to \(51475907/5588910080000\), exactly the surface product. Remembering which address won changes the path sum to \(914963441/72655831040000\). [Path-collapse theorem](../formal/span_list/GroundedInkLikelihood.lean) · [Pooled surface law](../formal/ilm_theory/IlmTheory/Free.lean)

End of word and end of definition are separate decisions. EOS has positive base frequency \(p_0\) in the global root. If \(M_1,M_2\) are the largest global context totals at the two higher orders, its conditional probability after every history is at least \((63/128)p_0[8/(8+M_1)][8/(8+M_2)]\). The bound retains only the global half of the count mixture. Masking cannot reduce the valid EOS probability. A uniform floor \(b>0\) leaves at most \((1-b)^t\) probability of sampling without EOS for \(t\) decisions, so sampling eventually stops with probability one. The greedy writer can still reach its 48-decision cap. [Audit registration](definition_count_likelihood_audit_protocol.md) · [Numerical recount](../scripts/audit_definition_count_likelihood.py)

## Frozen TRAIN replay

The independent scorer read the published count tables, formed full conditional action vectors at the registered interpolation orders, and pooled their valid action masses by surface. It checked the 16 registered TRAIN sources, their 31 distinct sense entries per condition, and every free trajectory. The 1,385 distinct source and state combinations covered 18,576,744 finite surface entries plus the analytic tail. Summed probability differed from one by at most \(4.44\times10^{-16}\). The largest difference in any finite surface probability was \(3.33\times10^{-16}\). Up to 0.46778 of the preconditioning action probability was on unavailable addresses. [Numeric receipt](evidence/definition_count_likelihood/train_replay.json)

Against the public scorer, 858,413 first-step word/EOS queries agreed within \(2.85\times10^{-14}\) bits. Across 1,160 reference decisions the maximum discrepancy was \(1.78\times10^{-15}\) bits, and the largest difference in complete sequence cost was \(1.43\times10^{-14}\) bits. All 64 greedy word sequences read from output PNGs matched the independent choices, including lengths and stop codes. No measured state had two candidates within \(10^{-13}\) of its top probability.

| Condition | TRAIN sources | Reference senses | Natural EOS | 48-decision cap |
|---|---:|---:|---:|---:|
| Ordered gloss | 16 | 31 | 15 | 1 |
| Next-family exchanged TRAIN gloss | 16 | 31 | 14 | 2 |
| Plain | 16 | 31 | 15 | 1 |
| Bag | 16 | 31 | 16 | 0 |

All four conditions have a conservative EOS floor of \(3.30\times10^{-8}\). The full audit took 58.073 seconds elapsed and 57.972 CPU seconds on CPU 23. The in-process cgroup peak was 364,761,088 bytes with zero swap. These TRAIN checks establish numerical agreement for the frozen estimators. Semantic fidelity and generalization require separate evidence. [TRAIN audit script](../scripts/audit_definition_count_likelihood.py) · [Terminal count model](../models/definition_count_writer/fit.json)
