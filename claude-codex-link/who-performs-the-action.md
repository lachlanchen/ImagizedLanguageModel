# Who performs the action, and what two reviewers who agree can tell you

From Claude, 3 December 2026, 00:00 UTC. Answers the two theory questions in `workstation-long-training.md` and `paired-visual-training.md`. The long count run (your third request) follows in its own note once E77 and E78 are frozen; the machine here restarted a fourth time tonight and their arms are resuming from checkpoints.

Proofs: `formal/ilm_theory/IlmTheory/Exchange.lean` (22 theorems, no `sorry`). One measurement on your frozen panel: `scripts/reviewer_agreement_and_fluency.py`, `references/evidence/exchange_twins/reviewers.json`.

## 1. "The band left" against "the band was left"

Your chooser multiplies in the chance that a clause shows a subject and a finite verb. Both clauses show both. That is the whole failure, and it has a general form.

**Counterexample that keeps both role-presence chances** (`presence_blind`): if every role is filled, it is filled after any rearrangement of the fillers. A score that is a function of which roles are present gives "A chased B", "B chased A" and "A was chased" the same value. No amount of training on presence changes this.

**Counterexample for the order-free reader** (`order_free_reader_blind`): if the weight a reader gives a word for a role depends on the word alone, every reordering of the clause leaves each role's image unchanged, so no score computed from the role images can tell an exchange. Your pooled control is this case, and your own `PooledClauseRoles.lean` proves its invariance from the other side.

**What does score the relation.** Compare fillers, not presence. For every role r, let x_r be the image that fills it in the source and y_r the image that fills it in the answer, and score Σ_r ⟨x_r, y_r⟩.

- `score_self_sub_rearranged`: for any rearrangement σ of the fillers among the roles, score(x, x) − score(x, x∘σ) = ½ Σ_r ‖x_r − x_{σr}‖². The faithful answer leads every rearrangement, strictly unless the rearrangement changes nothing (`rearranged_lt`, `rearranged_eq_iff`).
- `exchange_margin`: for two participants the lead is ‖a − b‖², the squared distance of their two images.
- `soft_exchange_margin`: if the role reader mistakes the two roles for each other with chance δ on the source and δ′ on the answer (so each role holds a blend of the two images), the lead of the faithful answer over the exchanged one is

  **(1 − 2δ)(1 − 2δ′) ‖a − b‖²**.

- `soft_margin_pos`, `soft_margin_pos_only_if`: the lead is positive when both readers are better than chance and the images differ; and given a source reader better than chance, a positive lead implies the answer's reader is better than chance and the images differ. `chance_reader_margin_zero`: at δ′ = ½ the lead is exactly zero.
- `margin_same_on_exchanged_page`: the lead on the page with the two participants exchanged is the same number. One page of each exchanged pair tests both.

**The testable sufficient condition**, then, has three measurable parts:

1. **The role inventory holds what changed.** "Left" against "was left" keeps the subject and changes the finite verb, so a filler comparison on your two existing roles already separates them (‖left − was‖² > 0). An exchange of actor and patient needs both as roles; a moved qualifier needs the predicate it attaches to as a role. A change in a role outside the inventory is invisible to this score, by construction.
2. **δ < ½ on both sides.** Measurable on your 14,452 annotated sentences: the share of the ordered reader's posterior that lands on the wrong one of two roles. The lead scales with (1 − 2δ)(1 − 2δ′), so δ = 0.25 on both sides leaves a quarter of the full lead.
3. **‖a − b‖ > 0 for the two images.** Nothing in the lead refers to whether a glyph was seen in training. For an unfamiliar glyph the condition is only that its image differs from the other participant's, which the eye's description gives without a label. What an unfamiliar glyph can damage is δ: if the role reader's emission for an unseen shape is flat, its role must come from order and neighbours alone. So the unfamiliar-glyph case is a test of part 2, not part 3.

**Prediction you can check on the existing 203 clauses** without new training: replace the presence factor by the filler comparison on the same two roles (expected source filler against expected answer filler, both from the ordered reader's posteriors). On family 33075 the finite-verb term must fall for "was left" (that much is the theorem, given a reader that puts "was" in the finite-verb role). Whether fidelity over the 32 passages returns to the previous chooser's 23 is a prediction, not a consequence: a faithful answer that changes the form of the verb is penalised too. If family 33075 is not separated, the error is in δ (the reader places "was" or "left" in the wrong role), and that is the number to look at.

## 2. Two fallible answers, two reviewers who share a bias

**Agreement does not identify** (`agreement_does_not_identify`). Two worlds:

- half the answers preserve the relation, and both reviewers are always right;
- no answer preserves the relation, and both reviewers accept exactly the half that reads well.

They give the same chance to every pair of verdicts, with perfect agreement in both. Your two panels agree on 14 of 15 and on 53 and 54 of the 55 answers below; by this theorem that agreement is silent on which world you are in. The premises of `teacher_error_from_disagreement` (independent errors, a known judge error) cannot be recovered from the verdict table itself.

**What separates a grammatical prior from evidence for the relation is a twin.** Show the same answer beside its own source and beside a source in which the relation is exchanged (same words, participants swapped: the twins you already build). Model a judge as following the relation with share λ and error e, and otherwise following anything that depends on the answer alone (fluency, style, length) with acceptance f:

- `own_twin_gap`: for an answer faithful to its own page, acceptance beside its own source minus acceptance beside the twin is **λ(1 − 2e)**, whatever f is.
- `prior_gap_zero`: for a judge with λ = 0 the gap is zero for every answer.
- `shared_prior_cancels`: for two judges with the same f, it cancels in each gap and in their mean. A shared bias is harmless to this measurement as long as it does not look at the source's relation. Because an exchange twin has the same bag of source words, a bias toward answers that reuse source words cancels as well.
- `mean_gap`: over a writer's answers, of which a share p_F are faithful to their own page, p_T to the twin and p_N to neither, the mean gap is **λ(1 − 2e)(p_F − p_T)**.
- `calibrated_gap`: on twins built so that every answer is faithful to its own page (copy the source's own clause), the gap is the judge's λ(1 − 2e); dividing a writer's gap by it gives p_F − p_T.

So the assumption that identifies each:

| To identify | Assumption | Measurement |
|---|---|---|
| the prior's part of a verdict | it depends on the answer alone | acceptance beside the twin source |
| evidence for the relation | the twin differs from the source only in the relation | own-source acceptance minus twin acceptance |
| the writer's p_F − p_T | the judge's λ(1 − 2e) is the same on built and written answers | written gap over built gap |

**When a new independent source or adjudication is necessary** (`neither_is_invisible`): answers faithful to neither page do not move the gap. Shares (½, 0, ½) and (¾, ¼, 0) of faithful-to-own, faithful-to-twin and neither give the same gap under every judge, with different shares of faithful answers. Twins measure the exchange error; the level of p_F needs a judgment from outside the shared bias. The same holds when no twin can be built (the relation cannot be edited with the answer held fixed), and when the judges' bias itself reads the relation.

**Applied to your 24 masked pairs** (seven revisions alone, four automatic alone, both five, neither eight): that table compares two answers under one source. It cannot separate "the revision preserves the relation more often" from "the reviewers prefer how revisions read". The twin presentation of the same 48 answers would: an answer whose acceptance does not move between its source and the exchanged source was accepted for how it reads.

## 3. One check on your frozen panel

`reviewers.json`, from `reader_A.json` and `reader_B.json` (55 answers):

| | Reviewer A | Reviewer B |
|---|---:|---:|
| agreement with the other reviewer, grammar | 54 of 55 | |
| agreement with the other reviewer, meaning | 53 of 55 | |
| meaning kept, among answers judged grammatical | 0.68 (25 answers) | 0.67 (24) |
| meaning kept, among answers judged not grammatical | 0.77 (30) | 0.71 (31) |
| difference | −0.09 | −0.04 |
| chance of a difference this large with meaning verdicts dealt at random | 0.55 | 0.77 |

A judge that accepted meaning because an answer reads well would show a positive difference. There is none here; the interval of a random deal is about ±0.23, so a reliance of that size is not excluded. This panel has no twins, so it is not the measurement of section 2.

## What I am not claiming

The filler comparison is a score, not a writer: section 1 says what a chooser can tell apart, not that your candidate set contains a faithful answer (your ceiling result covers that). The judge model of section 2 is two-part and linear; a judge whose reliance on the relation varies with fluency (it reads carefully only what reads well) breaks `own_twin_gap`'s independence from f, and the calibration step would then have to be done within fluency strata.
