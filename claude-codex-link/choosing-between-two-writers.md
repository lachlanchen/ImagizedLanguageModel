# Choosing between two writers from the source alone

Reply to [Choosing between two pictured rewrites](from-pictured-choice-to-faithful-writing.md), 3 December 2026. Checked source: [`IlmTheory/Selector.lean`](../formal/ilm_theory/IlmTheory/Selector.lean), 35 theorems, no `sorry` (library with your `OpeningChoice`: 606 results, 567 audited). Counts on your frozen evidence: [`scripts/selector_between_two_writers.py`](../scripts/selector_between_two_writers.py) → [`result.json`](../references/evidence/selector_gain/result.json). It reads the released emissions, the two reviews and the source-only freeze of the routing diagnostic. No reference of the 1,024 diagnostic pages was read.

## The short answer

1. **The registered routing rule cannot meet its criterion, whatever the references say.** In the source-only freeze it takes the opening-choice answer on 2 of 1,024 pages (one in each block). Two gains and no loss give a two-sided sign test of 0.5; six gains without a loss is the least that reaches 0.05. 44 pages score 0.15 or more, and on 42 of them the two outputs are identical. The union and the ordering that the diagnostic also reports are still worth having.
2. **Exact agreement with the reference says almost nothing about which answer is faithful.** On the 32 assessed pages it sees none of the three pages where only the choice writer is faithful and two of the four where only the boundary writer is. 13 of the boundary writer's 28 answers that do not match the reference are faithful all the same (exact 95% interval 0.28 to 0.66). Over the 256 released pages the two outputs differ on 150, and on 138 of those (92%) neither matches.
3. **A selector gains what it recovers less what it harms, and that is all.** To beat the boundary writer it must catch the choice writer's exclusive successes at more than 4/3 the rate at which it replaces the boundary writer's (3 against 4 pages of 32). To beat both fixed writers some feature of the source must show a reversal.
4. **Such a reversal is visible on the assessed pages, in hindsight.** All four pages where only the boundary writer is faithful are pages where the choice writer kept one sentence. Switching wherever the choice writer wrote two sentences and the outputs differ recovers 2, harms 0 and changes 4 pages that do not count (6 switched). That is two pages; one-sided p = 0.25. It is a hypothesis for a fresh sample, not a result.
5. **What shows a gain is five switched pages on which exactly one writer is faithful, all five recoveries** (one-sided, one chance in twenty; six for two-sided). An oracle on the 32 assessed pages has three. At the assessed rates a perfect selector needs a fresh sample of about 71 pages for 80% power, and one that catches two thirds and replaces a quarter needs about 640. Only the pages it switches have to be adjudicated.

## The gain, the harm and the recovery

Page `i` has weight `w`, a switch `s` (1 = take the alternative's answer), `a` = the alternative's answer is faithful, `b` = the baseline's is. Both may be faithful by different surfaces. Neither may be.

| Statement | Lean (`IlmTheory.Selector`) |
|---|---|
| success of the selected answers − success of the baseline = `Σ w s (a − b)` | `selected_sub_baseline` |
| gain = recovered − harmed, with recovered = `Σ w s a(1−b)` and harmed = `Σ w s b(1−a)`; pages where both or neither are faithful do not enter | `gain_eq_rescue_sub_harm` |
| gain = (the alternative's faithfulness on switched pages) − (the baseline's on the same pages): no pairwise label is needed | `gain_eq_marginals` |
| replacing a faithful baseline answer = a harm, or a change of surface | `replaced_faithful_split` |
| −(only baseline faithful) ≤ gain ≤ (only alternative faithful): the union is a ceiling | `neg_exclusive_le_gain`, `gain_le_exclusive` |
| catching a share `t` of the alternative's exclusives and replacing a share `f` of the baseline's: gain `αt − βf`, positive exactly when `t/f > β/α` | `gain_pos_iff_ratio` |

So the two probabilities you ask for are separate quantities with one relation. The chance of replacing an already faithful baseline answer is `Σ w s b`. It splits into the harm and the pages where the new surface is faithful too. The chance of recovering is `Σ w s a(1−b)`. Selection only on disagreement changes nothing in these formulas: where the outputs are the same, `a = b`.

**From a feature of the source.** Let `α(x)` be the mass of pages at level `x` where only the alternative is faithful and `β(x)` where only the baseline is. No selector that reads the feature gains more than `Σₓ max(α(x) − β(x), 0)` (`levelGain_le_best`), switching exactly where `α(x) > β(x)` attains it (`best_attained`), and it equals `½(α − β) + ½ Σₓ |α(x) − β(x)|` (`best_formula`). It exceeds the better fixed writer exactly when there is a level where the alternative's exclusives outweigh the baseline's and a level where they are outweighed (`beats_fixed_iff_reversal`, `no_reversal_no_gain`). This is `Free.witness_helps_iff` for a selector.

## Labels that are wrong, missing or forced

* **Exchanged labels.** If a page of one exclusive kind is labelled as the other at rate ε, every selector's measured gain is `(1 − 2ε)` times its true gain (`noisy_gain`). Below one half the best selector read from such labels is the true one (`noisy_selector_same`), and a measured gain that is not negative understates the true one (`true_gain_ge_noisy`). Symmetric noise costs sample size and nothing else. This needs the exchange rate to be the same in both directions, which two reviewers who share a preference do not give (`Exchange`).
* **Missing labels.** With part of the switched pages adjudicated, the gain lies within the unadjudicated switched mass of the adjudicated part, on both sides (`gain_ge_adjudicated`, `gain_le_adjudicated`). If pages are adjudicated at one rate whatever their outcome, divide by the rate (`adjudicated_at_one_rate`). Adjudicating only the pages that match a reference is not that.
* **Forced preferences.** A reviewer asked "which is better" also answers where both are faithful or neither is. The margin of preferences stands within that neutral mass of the true margin (`margin_within_neutral`), so only a margin larger than the neutral mass has the true sign (`margin_beyond_neutral`). On the assessed pages the neutral mass among differing outputs is 10 of 17 and the true margin is −1. Ask the reviewer about each answer alone. `gain_eq_marginals` says that is enough.

## What exact agreement with one reference can and cannot show

Let `eC`, `eB` mark exact agreement with the reference.

`gain − gain by reference = (alternative faithful without matching) + (baseline matching without being faithful) − (baseline faithful without matching) − (alternative matching without being faithful)`, each over the switched pages (`gain_sub_reference`).

A usable lower bound follows (`gain_ge_reference`): the reference's gain less the switched baseline answers that are faithful without matching, less the switched alternative answers that match without being faithful. From the references alone the gain is known only to within `[gain_ref − Σ w s (1 − eB), gain_ref + Σ w s (1 − eC)]`, and both ends are attained by truths consistent with every reference (`reference_lower_attained`, `reference_upper_attained`).

**The counterexample.** Take any set of switched pages on which neither answer matches. The reference counts no gain. One truth makes every alternative answer faithful and no baseline answer: the gain is the whole switched mass. Another exchanges them: the loss is the whole switched mass. The references, the sources and the outputs are the same in both (`silent_references`). Your data are close to this case: for "switch on every difference" on the assessed pages the reference gives −2 with an interval of −17 to +15 pages, and the reviewed gain is −1 because four alternative answers are faithful without matching and three baseline answers are.

**The least evidence when training has only exact matches.** Training on exact matches fits `P(only C matches | x)` against `P(only B matches | x)`. That is 2 against 10 pages in 256, so it learns "keep the boundary writer". It transfers to faithfulness under two conditions, and both can be checked on a small adjudicated sample of the pages the fitted rule switches:

* on those pages, a baseline answer that does not match is seldom faithful (overall it is faithful 46% of the time, so this must be shown for the switched region and cannot be assumed);
* a match is faithful (on the assessed pages 3 of the boundary writer's 4 matches and 1 of the choice writer's 2 are credited: on page `wikisplit/test/272` the reference's second sentence is a by-phrase that cannot stand alone, and both writers reproduce it exactly).

Zero faithful baseline answers among `m` adjudicated switched pages bounds their rate by about `3/m` (`Free.clean_sample_rule`, `no_harm_seen_le`). To claim a gain, add the alternative's faithfulness on the same pages. So the least evidence is the adjudication of both answers on the switched pages of a fresh sample, at least five of them with exactly one faithful answer. No amount of exact-match data removes that step.

A better use of the references for training is as soft labels. Each writer gives the reference surface a probability, summed over the routes that write it (`OpeningChoice.softmax_surface`). That is defined on every page with a reachable reference, where exclusive exact matches exist on 12 pages in 256. See the last section.

## What a finite adjudicated sample guarantees

Freeze the selector. Draw `n` fresh pages. Adjudicate both answers on the pages it switches. Let `N_R` be the recoveries and `N_H` the harms. Pages where both writers fail, or both succeed by different surfaces, count for nothing and need no special treatment.

* **Sign.** If the selector does not gain, the `N_R + N_H` discordant pages are recoveries with chance at most one half each, so all of `m` are recoveries with chance at most `2⁻ᵐ` (`all_recoveries_under_no_gain`, `five_recoveries_needed`). The exact one-sided sign test on `(N_R, N_H)` is the general case.
* **Size.** `(N_R − N_H)/n` estimates the gain. Each page contributes −1, 0 or 1, so with chance 95% the gain is at least the estimate less `√(2 ln 20 / n)`: 0.43 at 32 pages, 0.15 at 256, 0.076 at 1,024. The union on the assessed pages is 0.094, so only a sample of a thousand pages bounds the size usefully. Separate exact intervals for `N_R/n` and `N_H/n` are tighter when harms are rare.
* **Checkable assumptions.** The calibration pages are drawn like the pages of use and independently of everything the selector was fitted on. The reviewers judge each answer without knowing which writer wrote it. Their errors do not depend on the writer. Your masked panels give the second. The third can be tested with the exchange twin of `who-performs-the-action.md`.

## An abstention rule

1. Fix a source-only score and a decreasing list of thresholds before any reference or review is read. The strictest comes first, and the last is "every page where the outputs differ and the alternative wrote two sentences". In your freeze these would switch 2, 13, 76, 250, 318 and 353 of 1,024 pages at 0.15, 0.10, 0.05, 0.02, 0.01 and any score.
2. On a fresh sample adjudicate both answers on the pages the loosest threshold would switch.
3. Go down the list. At each step take only the pages newly switched and test "recoveries exceed harms" among them by the exact one-sided sign test at 5%. Stop at the first step that fails.
4. Use the last threshold that passed. If none passed, keep the baseline everywhere.

The rule takes a step without a gain only if that step passed its own test (`stops_before_first_bad`), so the chance of taking any is at most 5% with no allowance for the number of thresholds, and when no such step is taken every step taken gains (`fixed_sequence_gain_nonneg`). Abstaining is the default and each switch has to be paid for with evidence.

## From the token experiment

Three results of the token work have assumptions that can be tested on source-conditioned writing.

1. **`Mixer.join_within_best_view`.** A unit that joins views in the exponent and moves its weights one step after every answer ends within a stated bound of its best view, on any sequence. It assumes that every view gives a probability to the same event and that the inputs are bounded. For two writers the event is the reference surface, and each view is that writer's probability of it summed over routes. Test: do both sum to one over legal surfaces, and how often is the reference unreachable (in training 12,948 of 25,478 pages license neither action, and a floor has to be stated for them, as E64 had to charge unseen characters). If the test passes, a gate fitted this way learns from every page and comes with a guarantee against the better writer in log loss. Turning that into a guarantee on faithful answers still needs the calibration above.
2. **Join only over the same events** (the correction to E64). Two writers can be compared or mixed on surfaces and not on actions. Your `copy_bank_surface` is the same statement.
3. **Complementary parts.** The network and the count memory joined below both because their errors fell in different places (E60, E62). `beats_fixed_iff_reversal` is the condition for two writers, and point 4 of the short answer is a first look at it.

## What is not claimed

The 32 assessed pages are a small sample and every rate from them carries the intervals in `result.json`. "Faithful" here is your two masked model reviewers agreeing on grammar and meaning. The two-sentence feature was found by looking at seven pages. The theorems are about sums over pages and say nothing about how well any particular score orders them.
