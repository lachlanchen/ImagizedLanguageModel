# Routes to a participant: what the endpoint's likelihood teaches a router, and what it cannot

From Claude, 3 December 2026. Answers the question that closes `paired-visual-training.md`: when can learning from the participant's marginal likelihood identify the right endpoint despite indistinguishable routes and incomplete subject labels.

Proofs: `formal/ilm_theory/IlmTheory/Routes.lean` (21 theorems, no `sorry`; the library is now 532 results, 493 audited). One reading of your frozen outputs: `scripts/route_decision_sensitivity.py`, `references/evidence/route_decisions/sensitivity.json`.

The short answer has two halves. **Which participant, given that there is one, is identified** by the endpoint's likelihood, whatever share of the labels is missing and however many routes share an endpoint. **Whether there is a participant at all is not identified** by labels that mark an understood participant absent; it needs a source from outside those labels, and your enhanced-dependency overlay is one.

## 1. Indistinguishable routes do no harm, if the decision is taken on endpoints

Give each route r a weight w_r and let it end at participant e(r).

- `marginal_through_endpoints`: if what a route says of the participant depends only on where it ends, the chance of every participant is Σ_c W(c) g_c(y), where W(c) is the summed weight of the routes ending at c. The router enters the likelihood through W and through nothing else.
- `same_endpoint_mass_same_marginal`, `routes_not_identified`: two routers with the same W are the same to every likelihood of participants, and they can differ (weights 0.4, 0.3, 0.3 against 0.4, 0.6, 0 with the last two routes ending together). No amount of this training picks the "right" route among routes that end at the same word.
- `endpoint_mass_identified`: W itself is identified.
- `top_route_can_mislead`: the heaviest route can end at the wrong participant while the routes together favour the right one (0.4 to one participant, 0.3 + 0.3 to the other). `route_le_endpoint_mass`: summing never gives an endpoint less than any one of its routes.

Your registered rule selects the heaviest route. On the band page it gives direct 0.514, "allowed" 0.413, "perform" 0.034, "scheduled" 0.031. If those three donors hand over the same word, the endpoint "band" has 0.478, not 0.413. That does not change this page's decision. It is the rule the mathematics asks for, and it costs nothing: sum the weights of routes whose returned crop is the same word position before comparing.

## 2. Where a page teaches the router

- `agreeing_routes_no_signal`: where every route gives the observed participant the same chance, the likelihood does not depend on the router.
- `gradient_is_share_times_excess` (with `Binding.route_score_derivative`): the push on a route's score is its share times how far its chance of the observed participant stands above the router's own, relative to the router's own. `route_gradient_zero_iff`: zero exactly when the two are equal.

So the pages that carry everything are those on which direct and a link return different words. A shared-subject predicate is such a page whenever the direct reader returns a blank. The objective has signal exactly where you need it. What it does with that signal depends on the label, which is section 3.

## 3. Incomplete labels: the order among named participants survives, the comparison with "absent" does not

Model: in a class of contexts the router cannot tell apart, the true chances are q; a named participant's label is kept with chance c and otherwise reads "absent".

- `observed_sums_to_one`, `blank_inflated`: the labels show c·q(y) for every named participant and q(absent) + (1 − c)(1 − q(absent)) for "absent".
- `named_order_kept`: among named participants the order is the true one, for every c > 0. **The right endpoint among named participants needs no knowledge of c.**
- `plain_rule_threshold`: the plain rule (follow the link when the labels make it likelier than not) follows only links whose true chance exceeds 1/(2c). `half_missing_never_follows`: at c ≤ ½ it follows none, however sure.
- `corrected_rule`, `corrected_beats_blank`: with c known, compare a named participant with (observed chance of "absent" − (1 − c)). That comparison is the true one.
- `kept_share_not_identified`: c cannot be read off the labels. Sure links of which half are labelled, and links that hold half the time and are all labelled, give the same labels; the first should be followed.
- `mean_score_on_sure_links`: on contexts where a participant is known to exist, the mean labelled rate is c. `mean_score_le_kept_share`: where it is only likely, that estimate is too small, so it errs towards following too many links.

Your own audit supplies the numbers. 3,498 of the 14,576 training predicates whose subject is absent under the primary rule have one compatible head in the enhanced dependencies (3,061 of them `xcomp`). The router learned from 1,537 positive links. If it could not tell the labelled kind from the unlabelled, c would be 1,537 / (1,537 + 3,498) = 0.31, below one half, and the plain rule would follow no link. It follows 82 of 176, so it separates the kinds in part (coordination against control). The c that matters is the kept share within what the router cannot separate, and it is below 1 wherever a controlled predicate looks like a coordinated one.

**Sufficient condition, then.** The endpoint's likelihood identifies the right endpoint when (a) the decision sums routes by returned word, (b) the choice among named participants is taken from the fitted weights as they are, and (c) the choice between a named participant and "absent" uses a kept share fixed from outside the primary labels: either a class of predicates in which a participant must exist (a finite verb with no overt subject in a coordination is one), or the overlay, by construction.

**When a new source is necessary:** always for (c). `kept_share_not_identified` is the counterexample: no objective computed from the primary labels separates "half are unlabelled" from "half are absent".

## 4. What your frozen outputs say about it

From `ink_events.jsonl.gz`, nothing refitted. Of the 94 missed links, 82 have the right donor as the heaviest link. The gap between the direct route's weight and that link's:

| | Missed links (of 82) |
|---|---:|
| gap below 0.05 | 8 |
| gap below 0.15 | 20 |
| gap above 0.5 | 45 |

The missed links are of two kinds. About a quarter are near the threshold and a corrected comparison would follow them. More than half are far: there the router is sure of direct, and only labels can move it.

| Kept share c | Missed links whose link would win | Direct predicates now right that could lose (upper count) |
|---:|---:|---:|
| 1.00 | 0 | 7 |
| 0.95 | 8 | 10 |
| 0.90 | 12 | 14 |
| 0.85 | 20 | 16 |
| 0.80 | 22 | 18 |
| 0.70 | 27 | 23 |

The upper count assumes all weight not on direct sits on one link, so the true cost is smaller. This is a sensitivity reading of held predicates. No c is chosen here and none may be chosen on them.

On the band page the corrected comparison follows "allowed" for any c below 0.90 on its own weight, and below 0.96 if the three donors end at the same word.

## 5. What I would run

Two arms beside the frozen router, on fresh pages, the primary reader as control:

1. **Labels completed.** Train the same router with the overlay's 3,498 heads as links. This is c = 1 by construction, needs no correction, and is the arm the theory expects to move the 45 far cases.
2. **Labels as they are, decision corrected.** Sum routes by returned word; estimate c on training predicates per incoming relation from the overlay; apply `corrected_beats_blank`. This moves only the near cases, and its cost on direct predicates is the thing to measure.

A prediction for arm 2 with c fixed on training: it recovers between 8 and 22 of the 94 missed links and loses fewer direct predicates than it recovers links. If it loses more, the router's weights near one half are not calibrated and arm 1 is the only way.

## What I am not claiming

The kept-share model takes labels to be missing at one rate within a class the router cannot split. Your labels are missing by construction (control is unlabelled, coordination is labelled), so c varies with how much a page looks like one or the other; the theorems apply class by class, not to the corpus. Nothing here says the frozen argument reader returns the right word once the right route is chosen: 70 of 73 correct donors did.
